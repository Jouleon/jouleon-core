//! DC operating point and fixed-step transient analysis.

use serde::{Deserialize, Serialize};

use super::lu::Lu;
use super::stamp::{alpha, beta, DcMode, History, MnaSystem, StepMethod};
use super::switching::MAX_RECORDED_VALUES;
use super::transformer::Magnetics;
use super::{Circuit, ElementKind, NodeId};
use crate::{Error, Result};

/// Upper limit of transient steps per run (memory guard for the stored waveforms).
pub const MAX_STEPS: usize = 10_000_000;

/// Integration method after the first (backward Euler) step. Both are A-stable and second
/// order; BDF2 damps high-frequency components, trapezoidal does not (it can ring on
/// discontinuities).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntegrationMethod {
    /// Trapezoidal rule.
    Trapezoidal,
    /// Second-order backward differentiation formula (Gear).
    Bdf2,
}

/// Where a transient run starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InitialCondition {
    /// Capacitor voltages `v0` and inductor currents `i0` from the elements. The t = 0 point
    /// solves the circuit with capacitors as voltage sources and inductors as current sources;
    /// a capacitor in a loop with voltage sources (or other such capacitors) then gives
    /// [`Error::SingularMatrix`]. So does a node connected only to inductors and current
    /// sources (at t = 0 all its branch currents are fixed and its voltage is undetermined).
    Elements,
    /// The DC operating point at t = 0 (s), see [`Circuit::dc_operating_point`].
    OperatingPoint,
}

/// Settings of a fixed-step transient run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransientOptions {
    /// End time (s), finite, > 0. Rounded up to a whole number of steps.
    pub t_stop: f64,
    /// Fixed step h (s), finite, > 0, at most [`MAX_STEPS`] steps to `t_stop`.
    pub h: f64,
    /// Method after the first step.
    pub method: IntegrationMethod,
    /// Initial state.
    pub initial: InitialCondition,
}

impl TransientOptions {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        if !(self.t_stop.is_finite() && self.t_stop > 0.0) {
            return Err(Error::InvalidParameter(
                "t_stop must be finite and > 0 s".into(),
            ));
        }
        if !(self.h.is_finite() && self.h > 0.0) {
            return Err(Error::InvalidParameter("h must be finite and > 0 s".into()));
        }
        if self.t_stop / self.h > MAX_STEPS as f64 {
            return Err(Error::InvalidParameter(format!(
                "h must be >= t_stop / {MAX_STEPS} s"
            )));
        }
        Ok(())
    }

    pub(super) fn steps(&self) -> usize {
        // Tolerate round-off in t_stop / h so that 1e-3 / 1e-6 gives 1000, not 1001 steps.
        ((self.t_stop / self.h) * (1.0 - 1e-12)).ceil().max(1.0) as usize
    }
}

/// DC operating point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatingPoint {
    /// `node_voltages[k]` is the voltage (V) of `NodeId(k + 1)` against ground.
    pub node_voltages: Vec<f64>,
    /// Branch currents (A) of voltage sources and inductors, in element order; direction from
    /// the first to the second terminal through the element.
    pub branch_currents: Vec<f64>,
    /// Element names of `branch_currents`.
    pub branch_names: Vec<String>,
}

impl OperatingPoint {
    /// Voltage of node `n` (V); 0 for ground.
    pub fn voltage(&self, n: NodeId) -> f64 {
        n.0.checked_sub(1).map_or(0.0, |k| self.node_voltages[k])
    }

    /// Branch current (A) of the element with a branch current called `name` (voltage
    /// source, inductor, transformer winding, VCVS, amplifier output;
    /// [`super::Element::has_branch_current`]).
    pub fn current(&self, name: &str) -> Option<f64> {
        let k = self.branch_names.iter().position(|n| n == name)?;
        Some(self.branch_currents[k])
    }
}

/// Waveforms of a transient run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransientResult {
    /// Time points t_k = k·h (s), starting at 0.
    pub times: Vec<f64>,
    /// `node_voltages[j][k]`: voltage (V) of `NodeId(j + 1)` at `times[k]`.
    pub node_voltages: Vec<Vec<f64>>,
    /// `branch_currents[j][k]`: current (A) of branch `j` at `times[k]`, see `branch_names`.
    pub branch_currents: Vec<Vec<f64>>,
    /// Element names of the branch currents (voltage sources and inductors, element order).
    pub branch_names: Vec<String>,
    /// Number of LU factorisations performed (diagnostic of factorisation reuse).
    pub factorizations: usize,
}

impl TransientResult {
    /// Voltage waveform (V) of node `n`; zeros for ground.
    pub fn voltage(&self, n: NodeId) -> Vec<f64> {
        match n.0.checked_sub(1) {
            Some(k) => self.node_voltages[k].clone(),
            None => vec![0.0; self.times.len()],
        }
    }

    /// Current waveform (A) of the element with a branch current called `name` (voltage
    /// source, inductor, transformer winding, VCVS, amplifier output;
    /// [`super::Element::has_branch_current`]).
    pub fn current(&self, name: &str) -> Option<&[f64]> {
        let k = self.branch_names.iter().position(|n| n == name)?;
        Some(&self.branch_currents[k])
    }
}

impl TransientResult {
    fn record(&mut self, t: f64, nodes: &[f64], branches: &[f64]) {
        self.times.push(t);
        for (w, v) in self.node_voltages.iter_mut().zip(nodes) {
            w.push(*v);
        }
        for (w, v) in self.branch_currents.iter_mut().zip(branches) {
            w.push(*v);
        }
    }
}

/// Branch index per element; capacitors get one only with `with_caps`. Returns (map, count).
pub(super) fn layout(c: &Circuit, with_caps: bool) -> (Vec<Option<usize>>, usize) {
    let mut n = 0;
    let map = c
        .elements
        .iter()
        .map(|e| {
            let has = e.has_branch_current()
                || (with_caps && matches!(e.kind, ElementKind::Capacitor { .. }));
            has.then(|| {
                n += 1;
                n - 1
            })
        })
        .collect();
    (map, n)
}

/// Assembles and solves a DC-type system at t = 0 s. Returns the system and the solution.
fn solve_dc(c: &Circuit, mode: DcMode) -> Result<(MnaSystem, Vec<Option<usize>>, Vec<f64>)> {
    let (map, nb) = layout(c, mode == DcMode::InitialCondition);
    let mut sys = MnaSystem::new(c.node_count(), nb);
    for (e, br) in c.elements.iter().zip(&map) {
        e.stamp_dc(&mut sys, *br, 0.0, mode);
    }
    Magnetics::new(c, &[]).stamp_refs(&mut sys);
    let x = Lu::factor(&mut sys.a)?.solve(&sys.b)?;
    Ok((sys, map, x))
}

pub(super) fn branch_names(c: &Circuit) -> Vec<String> {
    c.elements
        .iter()
        .filter(|e| e.has_branch_current())
        .map(|e| e.name.clone())
        .collect()
}

impl Circuit {
    /// DC operating point at t = 0 s: capacitors open, inductors shorted, sources at their
    /// t = 0 value.
    ///
    /// Errors: [`Error::InvalidParameter`] from [`Circuit::validate`]; [`Error::SingularMatrix`]
    /// for a floating node (no DC path to ground, e.g. only capacitors), a loop of voltage
    /// sources and/or inductors, or a cut-set of current sources (and/or capacitors).
    pub fn dc_operating_point(&self) -> Result<OperatingPoint> {
        self.validate()?;
        self.reject_switched()?;
        let (sys, _, x) = solve_dc(self, DcMode::OperatingPoint)?;
        Ok(OperatingPoint {
            node_voltages: x[..sys.n_nodes].to_vec(),
            branch_currents: x[sys.n_nodes..].to_vec(),
            branch_names: branch_names(self),
        })
    }

    /// Fixed-step transient analysis from t = 0 to `opts.t_stop` (s).
    ///
    /// Step 1 uses backward Euler (L-stable start, no trapezoidal ringing on inconsistent
    /// initial values), all later steps `opts.method`. The LU factors are computed once per
    /// (h, method, topology) and reused for every step.
    ///
    /// Errors: [`Error::InvalidParameter`] also for more than [`super::MAX_RECORDED_VALUES`]
    /// stored values (time points × waveforms); as [`Circuit::dc_operating_point`] (a singular
    /// companion system means a loop of
    /// voltage sources or a cut-set of current sources); [`Error::NonFinite`] if a solution
    /// value is not finite.
    pub fn transient(&self, opts: &TransientOptions) -> Result<TransientResult> {
        self.validate()?;
        self.reject_switched()?;
        opts.validate()?;
        let n_nodes = self.node_count();
        let (map, nb) = layout(self, false);
        let steps = opts.steps();
        if (steps + 1).saturating_mul(1 + n_nodes + nb) > MAX_RECORDED_VALUES {
            return Err(Error::InvalidParameter(format!(
                "{steps} steps x {} waveforms are more than {MAX_RECORDED_VALUES} stored values: \
                 raise h or shorten the run",
                1 + n_nodes + nb
            )));
        }

        // Initial state x_0 of every reactive element and the t = 0 solution.
        let mode = match opts.initial {
            InitialCondition::Elements => DcMode::InitialCondition,
            InitialCondition::OperatingPoint => DcMode::OperatingPoint,
        };
        let (sys0, map0, x0) = solve_dc(self, mode)?;
        let mut hist: Vec<History> = self
            .elements
            .iter()
            .zip(&map0)
            .map(|(e, br)| {
                let x = match (&e.kind, br) {
                    (ElementKind::Capacitor { .. }, _) => sys0.voltage(&x0, e.a, e.b),
                    (_, Some(br)) if e.is_state() => x0[sys0.branch_row(*br)],
                    _ => 0.0,
                };
                History {
                    x,
                    x_prev: x,
                    y: 0.0,
                }
            })
            .collect();

        let mut res = TransientResult {
            times: Vec::with_capacity(steps + 1),
            node_voltages: vec![Vec::with_capacity(steps + 1); n_nodes],
            branch_currents: vec![Vec::with_capacity(steps + 1); nb],
            branch_names: branch_names(self),
            factorizations: 0,
        };
        // The t = 0 solve may number extra capacitor branches (InitialCondition): pick the
        // voltage-source and inductor currents by element.
        let b0: Vec<f64> = map
            .iter()
            .zip(&map0)
            .filter_map(|(br, br0)| br.and(br0.map(|k| x0[sys0.branch_row(k)])))
            .collect();
        res.record(0.0, &x0[..n_nodes], &b0);

        let mag = Magnetics::new(self, &[]);
        let mut sys = MnaSystem::new(n_nodes, nb);
        let mut lu: Option<(StepMethod, Lu)> = None;
        for k in 1..=steps {
            let t = k as f64 * opts.h;
            let method = match (k, opts.method) {
                (1, _) => StepMethod::BackwardEuler,
                (_, IntegrationMethod::Trapezoidal) => StepMethod::Trapezoidal,
                (_, IntegrationMethod::Bdf2) => StepMethod::Bdf2,
            };
            // Factorisation key: (method); h and topology are fixed within this run.
            if lu.as_ref().map(|(m, _)| *m) != Some(method) {
                sys.a.clear_values();
                for (e, br) in self.elements.iter().zip(&map) {
                    e.stamp_transient(&mut sys, *br, opts.h, method);
                }
                mag.stamp_matrix(&mut sys, &map, opts.h, method);
                lu = Some((method, Lu::factor(&mut sys.a)?));
                res.factorizations += 1;
            }
            sys.b.iter_mut().for_each(|v| *v = 0.0);
            for ((e, br), s) in self.elements.iter().zip(&map).zip(&hist) {
                e.stamp_rhs(&mut sys, *br, t, opts.h, method, s);
            }
            mag.stamp_rhs(&mut sys, &map, opts.h, method, |j| &hist[j]);
            let x = lu
                .as_ref()
                .map(|(_, f)| f.solve(&sys.b))
                .expect("factorised above")?;
            // Update histories: x_(n+1) from the solution, y_(n+1) = alpha·x_(n+1) − beta.
            for ((e, br), s) in self.elements.iter().zip(&map).zip(hist.iter_mut()) {
                let (x_new, y_new) = match (&e.kind, br) {
                    (ElementKind::Capacitor { c, .. }, _) => {
                        let v = sys.voltage(&x, e.a, e.b);
                        let y = alpha(method, *c, opts.h) * v - beta(method, *c, opts.h, s);
                        (v, y)
                    }
                    (ElementKind::Inductor { l, .. }, Some(br)) => {
                        let i = x[sys.branch_row(*br)];
                        (
                            i,
                            alpha(method, *l, opts.h) * i - beta(method, *l, opts.h, s),
                        )
                    }
                    // Winding: y = v − R·i, the inductive voltage Σ_j L_kj·di_j/dt.
                    (_, Some(br)) if e.is_winding() => {
                        let i = x[sys.branch_row(*br)];
                        let (r, _) = e.winding_r_i0().unwrap_or_default();
                        (i, sys.voltage(&x, e.a, e.b) - r * i)
                    }
                    _ => continue,
                };
                *s = History {
                    x: x_new,
                    x_prev: s.x,
                    y: y_new,
                };
            }
            res.record(t, &x[..n_nodes], &x[n_nodes..]);
        }
        Ok(res)
    }
}
