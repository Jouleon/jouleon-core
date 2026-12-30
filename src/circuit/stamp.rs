//! MNA assembly: the system container and the element stamps.
//!
//! Stamps follow Ho, Ruehli, Brennan (1975) and Vlach & Singhal, 2nd ed., ch. 13.

use super::sparse::SparseMatrix;
use super::{Element, ElementKind, NodeId};

/// Integration rule of one transient step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepMethod {
    BackwardEuler,
    Trapezoidal,
    Bdf2,
}

/// What a DC-type solve stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DcMode {
    /// Operating point: capacitors open, inductors shorted.
    OperatingPoint,
    /// t = 0 of a transient with element initial values: capacitors are voltage sources `v0`
    /// (with their own branch row), inductors current sources `i0`.
    InitialCondition,
}

/// Integration history of a reactive element, written as y = k·dx/dt:
/// capacitor x = v (V), y = i (A), k = C (F); inductor x = i (A), y = v (V), k = L (H).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct History {
    /// x at t_n.
    pub x: f64,
    /// x at t_(n−1) (BDF2 only).
    pub x_prev: f64,
    /// y at t_n (trapezoidal only).
    pub y: f64,
}

/// Companion model y_(n+1) = alpha·x_(n+1) − beta of y = k·dx/dt with constant step h (s):
/// - backward Euler: alpha = k/h, beta = (k/h)·x_n
/// - trapezoidal: alpha = 2k/h, beta = (2k/h)·x_n + y_n
/// - BDF2 (Gear 1971, constant h): alpha = 3k/(2h), beta = k/(2h)·(4x_n − x_(n−1))
///
/// Returns `alpha` (S for a capacitor, Ω for an inductor).
pub(crate) fn alpha(method: StepMethod, k: f64, h: f64) -> f64 {
    match method {
        StepMethod::BackwardEuler => k / h,
        StepMethod::Trapezoidal => 2.0 * k / h,
        StepMethod::Bdf2 => 1.5 * k / h,
    }
}

/// `beta` of the companion model (A for a capacitor, V for an inductor), see [`alpha`].
pub(crate) fn beta(method: StepMethod, k: f64, h: f64, s: &History) -> f64 {
    match method {
        StepMethod::BackwardEuler => k / h * s.x,
        StepMethod::Trapezoidal => 2.0 * k / h * s.x + s.y,
        StepMethod::Bdf2 => k / (2.0 * h) * (4.0 * s.x - s.x_prev),
    }
}

/// MNA system A·x = b with a sparse matrix: rows/columns 0..n_nodes are node voltages of
/// `NodeId(1..)`, then branch currents.
#[derive(Debug, Clone)]
pub(crate) struct MnaSystem {
    pub n_nodes: usize,
    pub a: SparseMatrix,
    pub b: Vec<f64>,
}

fn row(n: NodeId) -> Option<usize> {
    n.0.checked_sub(1)
}

impl MnaSystem {
    pub fn new(n_nodes: usize, n_branches: usize) -> Self {
        let dim = n_nodes + n_branches;
        Self {
            n_nodes,
            a: SparseMatrix::new(dim),
            b: vec![0.0; dim],
        }
    }

    fn add_a(&mut self, r: Option<usize>, c: Option<usize>, v: f64) {
        if let (Some(r), Some(c)) = (r, c) {
            self.a.add(r, c, v);
        }
    }

    fn add_b(&mut self, r: Option<usize>, v: f64) {
        if let Some(r) = r {
            self.b[r] += v;
        }
    }

    /// Conductance g (S) between nodes a and b.
    fn conductance(&mut self, a: NodeId, b: NodeId, g: f64) {
        let (ra, rb) = (row(a), row(b));
        self.add_a(ra, ra, g);
        self.add_a(rb, rb, g);
        self.add_a(ra, rb, -g);
        self.add_a(rb, ra, -g);
    }

    /// Current i (A) flowing from `from` through an element into `to`.
    pub(crate) fn current(&mut self, from: NodeId, to: NodeId, i: f64) {
        self.add_b(row(from), -i);
        self.add_b(row(to), i);
    }

    /// Branch current unknown `br` flows a → b (KCL columns) and its constraint row starts with
    /// v_a − v_b.
    fn branch(&mut self, br: usize, a: NodeId, b: NodeId) {
        let k = Some(self.n_nodes + br);
        self.add_a(row(a), k, 1.0);
        self.add_a(row(b), k, -1.0);
        self.add_a(k, row(a), 1.0);
        self.add_a(k, row(b), -1.0);
    }

    /// KCL columns only (branch current a → b), for a branch whose row is not a voltage law.
    fn branch_kcl(&mut self, br: usize, a: NodeId, b: NodeId) {
        let k = Some(self.n_nodes + br);
        self.add_a(row(a), k, 1.0);
        self.add_a(row(b), k, -1.0);
    }

    /// Branch `br` (current a → b) with the row v_a − v_b − r·i = 0 (r in Ω, ≥ 0).
    pub(crate) fn resistive_branch(&mut self, br: usize, a: NodeId, b: NodeId, r: f64) {
        self.branch(br, a, b);
        let k = self.n_nodes + br;
        self.a.add(k, k, -r);
    }

    /// Branch `br` (current a → b) fixed to i = `i` (A): a current source with a branch row.
    pub(crate) fn fixed_current(&mut self, br: usize, a: NodeId, b: NodeId, i: f64) {
        let k = self.n_nodes + br;
        self.branch_kcl(br, a, b);
        self.a.set(k, k, 1.0);
        self.b[k] = i;
    }

    /// Adds v_a − v_b to row `br` (a voltage law without KCL columns, for an auxiliary
    /// unknown that is not a branch current).
    pub(crate) fn voltage_row(&mut self, br: usize, a: NodeId, b: NodeId) {
        let k = Some(self.n_nodes + br);
        self.add_a(k, row(a), 1.0);
        self.add_a(k, row(b), -1.0);
    }

    /// Adds `k`·(v_cp − v_cn) to row `br` (the control term of a controlled branch).
    fn control_row(&mut self, br: usize, control: [NodeId; 2], k: f64) {
        let r = Some(self.n_nodes + br);
        self.add_a(r, row(control[0]), k);
        self.add_a(r, row(control[1]), -k);
    }

    /// Current `gm`·(v_cp − v_cn) (A) flowing from `a` through an element into `b`.
    fn transconductance(&mut self, a: NodeId, b: NodeId, control: [NodeId; 2], gm: f64) {
        let (cp, cn) = (row(control[0]), row(control[1]));
        self.add_a(row(a), cp, gm);
        self.add_a(row(a), cn, -gm);
        self.add_a(row(b), cp, -gm);
        self.add_a(row(b), cn, gm);
    }

    /// Adds `v` to the matrix entry (row of branch `row_br`, column of branch `col_br`).
    pub(crate) fn add_branch_entry(&mut self, row_br: usize, col_br: usize, v: f64) {
        let (r, c) = (self.n_nodes + row_br, self.n_nodes + col_br);
        self.a.add(r, c, v);
    }

    /// Replaces the voltage law v_a − v_b = … of branch row `row_br` by a law on branch
    /// currents: the entries of v_a and v_b become 0 (they stay in the pattern), the entry of
    /// each branch in `currents` is set to its coefficient, and the right-hand side to `rhs`.
    /// The KCL columns of the branch stay.
    pub(crate) fn replace_voltage_row(
        &mut self,
        row_br: usize,
        a: NodeId,
        b: NodeId,
        currents: impl Iterator<Item = (usize, f64)>,
        rhs: f64,
    ) {
        let k = self.n_nodes + row_br;
        for n in [row(a), row(b)].into_iter().flatten() {
            self.a.set(k, n, 0.0);
        }
        for (br, v) in currents {
            self.a.set(k, self.n_nodes + br, v);
        }
        self.b[k] = rhs;
    }

    /// Replaces the law i = … of branch row `row_br` ([`Self::fixed_current`]) by one on voltages and
    /// currents: `k`·(v_a − v_b) for each of `voltages` and `k`·i for each branch of `currents`, with the
    /// right-hand side `rhs`. The KCL columns of the branch stay.
    pub(crate) fn replace_current_row(
        &mut self,
        row_br: usize,
        voltages: &[(NodeId, NodeId, f64)],
        currents: &[(usize, f64)],
        rhs: f64,
    ) {
        let k = self.n_nodes + row_br;
        self.a.set(k, k, 0.0);
        for &(a, b, v) in voltages {
            self.control_row(row_br, [a, b], v);
        }
        for &(br, v) in currents {
            self.add_branch_entry(row_br, br, v);
        }
        self.b[k] = rhs;
    }

    /// Independent source of the value `v` between a and b: a voltage source (V) with the branch `br`, a
    /// current source (A, a → b) without one. Matrix and right-hand side.
    pub(crate) fn source(&mut self, br: Option<usize>, a: NodeId, b: NodeId, v: f64) {
        if let Some(br) = br {
            self.branch(br, a, b);
        }
        self.source_rhs(br, a, b, v);
    }

    /// Right-hand side of [`Self::source`].
    pub(crate) fn source_rhs(&mut self, br: Option<usize>, a: NodeId, b: NodeId, v: f64) {
        match br {
            Some(br) => self.branch_rhs(br, v),
            None => self.current(a, b, v),
        }
    }

    /// Adds v to the right-hand side of branch row `br` (V or A).
    pub(crate) fn branch_rhs(&mut self, br: usize, v: f64) {
        let k = self.n_nodes + br;
        self.b[k] += v;
    }

    pub fn branch_row(&self, br: usize) -> usize {
        self.n_nodes + br
    }

    /// Voltage v_a − v_b (V) from a solution vector.
    pub fn voltage(&self, x: &[f64], a: NodeId, b: NodeId) -> f64 {
        let v = |n: NodeId| row(n).map_or(0.0, |r| x[r]);
        v(a) - v(b)
    }
}

impl Element {
    /// Stamp of a controlled element (no time, no history; the same in every analysis).
    /// Returns false for other kinds.
    /// - VCVS: branch row v_a − v_b − gain·(v_cp − v_cn) = 0;
    /// - VCCS: gm·(v_cp − v_cn) leaves node `a` and enters node `b`;
    /// - ideal operational amplifier (nullor): the branch current a → b is the output
    ///   current (KCL columns only) and its row is v_p − v_n = 0.
    fn stamp_controlled(&self, sys: &mut MnaSystem, br: Option<usize>) -> bool {
        let (a, b) = (self.a, self.b);
        match (&self.kind, br) {
            (ElementKind::Vcvs { gain, control }, Some(br)) => {
                sys.branch(br, a, b);
                sys.control_row(br, *control, -gain);
            }
            (ElementKind::Vccs { gm, control }, _) => sys.transconductance(a, b, *control, *gm),
            (ElementKind::OpAmp { inputs }, Some(br)) => {
                sys.branch_kcl(br, a, b);
                sys.control_row(br, *inputs, 1.0);
            }
            _ => return false,
        }
        true
    }

    /// DC-type stamp (matrix and right-hand side) at time `t` (s); `br` is the element's branch
    /// index, if it has one in this solve.
    pub(crate) fn stamp_dc(&self, sys: &mut MnaSystem, br: Option<usize>, t: f64, mode: DcMode) {
        let (a, b) = (self.a, self.b);
        if self.stamp_controlled(sys, br) {
            return;
        }
        match (&self.kind, br) {
            (ElementKind::Resistor { r }, _) => sys.conductance(a, b, 1.0 / r),
            (ElementKind::Capacitor { v0, .. }, Some(br)) => {
                // InitialCondition only: voltage source v0.
                sys.branch(br, a, b);
                sys.branch_rhs(br, *v0);
            }
            (ElementKind::Capacitor { .. }, None) => {} // open circuit
            (ElementKind::Inductor { i0, .. }, Some(br)) => {
                if mode == DcMode::InitialCondition {
                    // Branch row: i = i0.
                    let k = sys.branch_row(br);
                    sys.branch_kcl(br, a, b);
                    sys.a.set(k, k, 1.0);
                    sys.b[k] = *i0;
                } else {
                    sys.branch(br, a, b); // short: v_a − v_b = 0
                }
            }
            (ElementKind::VoltageSource(w), Some(br)) => {
                sys.branch(br, a, b);
                sys.branch_rhs(br, w.value(t));
            }
            (ElementKind::CurrentSource(w), _) => sys.current(a, b, w.value(t)),
            (ElementKind::Transformer { .. } | ElementKind::Winding { .. }, Some(br)) => {
                let (r, i0) = self.winding_r_i0().unwrap_or_default();
                if mode == DcMode::InitialCondition {
                    sys.fixed_current(br, a, b, i0);
                } else {
                    sys.resistive_branch(br, a, b, r); // DC: v_a − v_b = R·i
                }
            }
            _ => {} // no branch where the layout gives one: cannot happen
        }
    }

    /// Matrix part of the transient stamp for step `h` (s) and `method`. It does not depend on
    /// time or history, which is what makes the LU factors reusable.
    pub(crate) fn stamp_transient(
        &self,
        sys: &mut MnaSystem,
        br: Option<usize>,
        h: f64,
        method: StepMethod,
    ) {
        let (a, b) = (self.a, self.b);
        if self.stamp_controlled(sys, br) {
            return;
        }
        match (&self.kind, br) {
            (ElementKind::Resistor { r }, _) => sys.conductance(a, b, 1.0 / r),
            (ElementKind::Capacitor { c: k, .. } | ElementKind::Inductor { l: k, .. }, _) => {
                self.stamp_companion(sys, br, alpha(method, *k, h))
            }
            (ElementKind::VoltageSource(_), Some(br)) => sys.branch(br, a, b),
            // v_a − v_b − R·i − Σ_j α(L_kj)·i_j = −β: the inductance terms are stamped per
            // transformer by `Magnetics::stamp_matrix`.
            (ElementKind::Transformer { .. } | ElementKind::Winding { .. }, Some(br)) => {
                let (r, _) = self.winding_r_i0().unwrap_or_default();
                sys.resistive_branch(br, a, b, r);
            }
            _ => {}
        }
    }

    /// Right-hand-side part of the transient stamp at the new time `t` (s), from the element's
    /// integration history `hist`.
    pub(crate) fn stamp_rhs(
        &self,
        sys: &mut MnaSystem,
        br: Option<usize>,
        t: f64,
        h: f64,
        method: StepMethod,
        hist: &History,
    ) {
        let (a, b) = (self.a, self.b);
        match (&self.kind, br) {
            (ElementKind::Capacitor { c: k, .. } | ElementKind::Inductor { l: k, .. }, _) => {
                self.stamp_companion_rhs(sys, br, beta(method, *k, h, hist))
            }
            (ElementKind::VoltageSource(w), Some(br)) => sys.branch_rhs(br, w.value(t)),
            (ElementKind::CurrentSource(w), _) => sys.current(a, b, w.value(t)),
            _ => {}
        }
    }
}

impl Element {
    /// Matrix part of the companion model y = `alpha`·x − β of a capacitor (`alpha` in S) or an
    /// inductor with the branch `br` (`alpha` in Ω), linear or in one segment of its characteristic.
    pub(crate) fn stamp_companion(&self, sys: &mut MnaSystem, br: Option<usize>, alpha: f64) {
        match br {
            // v_a − v_b − alpha·i = −beta
            Some(br) => {
                sys.branch(br, self.a, self.b);
                let k = sys.branch_row(br);
                sys.a.add(k, k, -alpha);
            }
            None => sys.conductance(self.a, self.b, alpha),
        }
    }

    /// Right-hand side of the companion model of [`Self::stamp_companion`]: `beta` in A for a
    /// capacitor, in V for an inductor.
    pub(crate) fn stamp_companion_rhs(&self, sys: &mut MnaSystem, br: Option<usize>, beta: f64) {
        match br {
            Some(br) => sys.branch_rhs(br, -beta),
            // i = alpha·v − beta: beta is a current b → a, i.e. into node a.
            None => sys.current(self.b, self.a, beta),
        }
    }

    /// Matrix and right-hand side of a switch or diode with branch `br` in state `on`
    /// (piecewise-linear model, branch current a → b):
    /// - on: v_a − v_b − r_on·i = v_f0 (v_f0 = 0 for a switch, v_ce0 for an IGBT, v_t0 for a thyristor); r_on = 0 is an exact short;
    /// - off: (v_a − v_b)/r_off − i = 0.
    ///
    /// Does nothing for other kinds. `on_state` (r_on in Ω, v_f0 in V) replaces the on-state
    /// parameters of the element (junction temperature of a run over time).
    pub(crate) fn stamp_switched(
        &self,
        sys: &mut MnaSystem,
        br: usize,
        on: bool,
        on_state: Option<(f64, f64)>,
    ) {
        let (r_on, r_off, v_f0) = match &self.kind {
            ElementKind::Switch { r_on, r_off, .. } => (*r_on, *r_off, 0.0),
            ElementKind::Diode { r_on, r_off, v_f0 } => (*r_on, *r_off, *v_f0),
            ElementKind::Igbt {
                r_on, r_off, v_ce0, ..
            } => (*r_on, *r_off, *v_ce0),
            ElementKind::Thyristor {
                r_on, r_off, v_t0, ..
            } => (*r_on, *r_off, *v_t0),
            _ => return,
        };
        let (r_on, v_f0) = on_state.unwrap_or((r_on, v_f0));
        let (a, b) = (self.a, self.b);
        let k = Some(sys.branch_row(br));
        sys.branch_kcl(br, a, b);
        if on {
            sys.add_a(k, row(a), 1.0);
            sys.add_a(k, row(b), -1.0);
            sys.add_a(k, k, -r_on);
            sys.branch_rhs(br, v_f0);
        } else {
            sys.add_a(k, row(a), 1.0 / r_off);
            sys.add_a(k, row(b), -1.0 / r_off);
            sys.add_a(k, k, -1.0);
        }
    }

    /// Stamp of the consistent (algebraic) solution at time `t` (s) for given reactive states:
    /// a capacitor is a voltage source `state` (V, needs a branch `br`), an inductor a current
    /// source `state` (A); switches and diodes in state `on`, with the parameters `on_state` if given
    /// ([`Self::stamp_switched`]); other kinds as in DC.
    pub(crate) fn stamp_consistent(
        &self,
        sys: &mut MnaSystem,
        br: Option<usize>,
        t: f64,
        state: f64,
        on: bool,
        on_state: Option<(f64, f64)>,
    ) {
        let (a, b) = (self.a, self.b);
        match (&self.kind, br) {
            (ElementKind::Capacitor { .. } | ElementKind::NonlinearCapacitor { .. }, Some(br)) => {
                sys.branch(br, a, b);
                sys.branch_rhs(br, state);
            }
            (
                ElementKind::Inductor { .. }
                | ElementKind::SaturableInductor { .. }
                | ElementKind::Transformer { .. }
                | ElementKind::Winding { .. },
                Some(br),
            ) => sys.fixed_current(br, a, b, state),
            (
                ElementKind::Switch { .. }
                | ElementKind::Diode { .. }
                | ElementKind::Igbt { .. }
                | ElementKind::Thyristor { .. },
                Some(br),
            ) => self.stamp_switched(sys, br, on, on_state),
            _ => self.stamp_dc(sys, br, t, DcMode::OperatingPoint),
        }
    }
}

impl Element {
    /// DC operating-point stamp of a switched circuit at time `t` (s): a capacitor is open
    /// (its branch `br` carries i = 0), an inductor a short (v_a − v_b = 0), switches and
    /// diodes in state `on`, other kinds as in [`Element::stamp_dc`].
    pub(crate) fn stamp_dc_switched(
        &self,
        sys: &mut MnaSystem,
        br: Option<usize>,
        t: f64,
        on: bool,
    ) {
        let (a, b) = (self.a, self.b);
        match (&self.kind, br) {
            (ElementKind::Capacitor { .. } | ElementKind::NonlinearCapacitor { .. }, Some(br)) => {
                let k = sys.branch_row(br);
                sys.branch_kcl(br, a, b);
                sys.a.set(k, k, 1.0);
            }
            (ElementKind::Inductor { .. } | ElementKind::SaturableInductor { .. }, Some(br)) => {
                sys.branch(br, a, b)
            }
            (ElementKind::Transformer { .. } | ElementKind::Winding { .. }, Some(br)) => {
                let (r, _) = self.winding_r_i0().unwrap_or_default();
                sys.resistive_branch(br, a, b, r);
            }
            (
                ElementKind::Switch { .. }
                | ElementKind::Diode { .. }
                | ElementKind::Igbt { .. }
                | ElementKind::Thyristor { .. },
                Some(br),
            ) => self.stamp_switched(sys, br, on, None),
            _ => self.stamp_dc(sys, br, t, DcMode::OperatingPoint),
        }
    }
}
