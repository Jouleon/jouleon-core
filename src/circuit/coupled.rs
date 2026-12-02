//! Fixed-step transient analysis with external n-port devices given as per-step Thevenin
//! companions ([`CompanionDevice`]), e.g. a finite-element field region (V12-CORE-01).
//!
//! **Companion model.** For a step of size h (s) from t − h to t a device with n ports gives an
//! n×n resistance matrix R_eq(h) in Ω (constant while h is unchanged, so the LU factors of
//! the MNA system are reused for every step) and a history voltage vector v_hist (V) such
//! that, at the end of the step,
//!
//! v_port = R_eq·i_port + v_hist.
//!
//! This is the Thevenin form of the companion models of reactive elements (Vlach & Singhal,
//! *Computer Methods for Circuit Analysis and Design*, 2nd ed., ch. 13): a lumped inductor L
//! with backward Euler has R_eq = L/h and v_hist = −(L/h)·i_n.
//!
//! **Sign convention.** Port p is bound to a node pair (a, b): v_p = v_a − v_b (V) and the port
//! current i_p (A) flows from `a` through the device to `b` (the passive, load convention of
//! every [`super::Element`]); the device absorbs the power Σ_p v_p·i_p.
//!
//! **MNA stamp.** Each port has one branch-current unknown, appended after the branch currents
//! of the circuit: KCL ±i_p in the rows of a and b, and the branch row
//! v_a − v_b − Σ_q R_eq,pq·i_q = v_hist,p.
//!
//! **Non-linear devices** ([`CompanionDevice::is_nonlinear`], e.g. a field region with B-H
//! curves) have a companion that depends on their state. Every step is then solved by
//! Newton–Raphson on the coupled system: the device is linearised at its current iterate
//! ([`CompanionDevice::linearize`], tangent R_eq and v_hist), the MNA system with these stamps
//! is factorised and solved, and the new port currents go back to the device, which updates
//! its iterate and linearises again. The step is accepted with the last circuit solution as
//! soon as every device reports that the update from that solution did not move its state
//! (its own tolerance); at most [`MAX_NEWTON_ITERATIONS`] solves per step. Linear devices in
//! the same run return their constant companion and count as converged. A run with linear
//! devices only keeps one factorisation per (h, method).
//!
//! **Start.** Devices start de-energised (all port currents 0 at t = 0). In the t = 0 solve
//! they are open circuits (branch row i_p = 0); the circuit elements start as in
//! [`Circuit::transient`] ([`InitialCondition`]). A node that is connected only through
//! device ports (and capacitors or current sources) therefore has no defined voltage at
//! t = 0 and gives [`Error::SingularMatrix`].

use serde::{Deserialize, Serialize};

use super::analysis::{branch_names, layout};
use super::lu::Lu;
use super::stamp::{alpha, beta, DcMode, History, MnaSystem, StepMethod};
use super::transformer::Magnetics;
use super::{
    Circuit, Control, ElementKind, InitialCondition, IntegrationMethod, NodeId, Progress,
    TransientOptions, TransientResult,
};
use crate::{Error, Result};

/// An external n-port with a per-step Thevenin companion (see the [module docs](self)).
///
/// The solver calls, in this order: [`CompanionDevice::resistance`] once per step size,
/// then for every step [`CompanionDevice::history`] and, after the circuit solve,
/// [`CompanionDevice::accept`] with the solved port currents and voltages. A device only
/// moves its internal state forward in `accept`; `history` and `resistance` may be called
/// again for the same step without changing the result.
pub trait CompanionDevice {
    /// Number of ports n (count, ≥ 1, constant).
    fn ports(&self) -> usize;

    /// Resistance matrix R_eq(h) of the companion for the step size `h` (s, finite, > 0),
    /// row-major n×n, in Ω: v_port = R_eq·i_port + v_hist. It must not depend on the state.
    ///
    /// Errors: whatever the device reports ([`Error`]).
    fn resistance(&mut self, h: f64) -> Result<Vec<f64>>;

    /// History voltage v_hist (V, n entries) of the step that ends at time `t` (s) with size
    /// `h` (s), from the state accepted at t − h.
    ///
    /// Errors: whatever the device reports ([`Error`]).
    fn history(&mut self, t: f64, h: f64) -> Result<Vec<f64>>;

    /// Accepts the solved step ending at `t` (s) with size `h` (s): port currents `currents`
    /// (A) and port voltages `voltages` (V), n entries each, signs as in the module docs.
    ///
    /// Errors: whatever the device reports ([`Error`]).
    fn accept(&mut self, t: f64, h: f64, currents: &[f64], voltages: &[f64]) -> Result<()>;

    /// Whether the companion depends on the device state (a non-linear device, solved by the
    /// Newton loop of the module docs). Default: `false`.
    fn is_nonlinear(&self) -> bool {
        false
    }

    /// Newton linearisation of the step ending at `t` (s) with size `h` (s). `currents` is
    /// `None` at the start of a step (linearise at the state accepted at t − h, or a
    /// prediction from it) and then the port currents (A, n entries) of the latest circuit
    /// solve, which the device uses to update its iterate before it linearises again.
    /// [`Linearization::converged`] reports that this update did not move the state within
    /// the device's tolerance (always `false` for `None`); the solver then accepts the step
    /// with these currents and calls [`CompanionDevice::accept`] next.
    ///
    /// Default (linear devices): the constant companion [`CompanionDevice::resistance`] and
    /// [`CompanionDevice::history`], converged.
    ///
    /// Errors: whatever the device reports ([`Error`]).
    fn linearize(&mut self, t: f64, h: f64, currents: Option<&[f64]>) -> Result<Linearization> {
        let _ = currents;
        Ok(Linearization {
            r_eq: self.resistance(h)?,
            v_hist: self.history(t, h)?,
            converged: true,
        })
    }
}

/// Tangent companion of a non-linear device ([`CompanionDevice::linearize`]):
/// v_port ≈ R_eq·i_port + v_hist near the current iterate.
#[derive(Debug, Clone, PartialEq)]
pub struct Linearization {
    /// Tangent resistance matrix, row-major n×n, Ω.
    pub r_eq: Vec<f64>,
    /// History voltage of the linearisation, n entries, V.
    pub v_hist: Vec<f64>,
    /// The update from the last port currents did not move the device state (within the
    /// device's tolerance).
    pub converged: bool,
}

/// Maximum Newton solves per step of [`Circuit::transient_coupled`] with non-linear devices
/// (count).
pub const MAX_NEWTON_ITERATIONS: usize = 50;

/// A [`CompanionDevice`] bound to circuit nodes for [`Circuit::transient_coupled`].
pub struct CoupledDevice<'a> {
    /// Name of the device (for error messages and the result).
    pub name: String,
    /// Node pair (a, b) of every port, in port order; `ports.len()` must equal
    /// [`CompanionDevice::ports`]. v_p = v_a − v_b, i_p flows a → b through the device.
    pub ports: Vec<(NodeId, NodeId)>,
    /// The device.
    pub device: &'a mut dyn CompanionDevice,
}

impl std::fmt::Debug for CoupledDevice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoupledDevice")
            .field("name", &self.name)
            .field("ports", &self.ports)
            .finish_non_exhaustive()
    }
}

/// Waveforms of [`Circuit::transient_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledTransientResult {
    /// Node voltages and circuit branch currents as in [`Circuit::transient`]; the
    /// `factorizations` count includes the device stamps.
    pub transient: TransientResult,
    /// Device names, in the order of the `devices` argument.
    pub device_names: Vec<String>,
    /// `port_currents[d][p][k]`: current (A) of port p of device d at `times[k]`, a → b
    /// through the device (0 at t = 0).
    pub port_currents: Vec<Vec<Vec<f64>>>,
    /// `port_voltages[d][p][k]`: voltage v_a − v_b (V) of port p of device d at `times[k]`.
    pub port_voltages: Vec<Vec<Vec<f64>>>,
    /// Newton solves of the whole run (count; equal to the number of steps when no device is
    /// non-linear).
    #[serde(default)]
    pub newton_iterations: usize,
}

/// Adds `v` at (r, c) of the dense MNA matrix (ground rows/columns are skipped).
fn add(sys: &mut MnaSystem, r: Option<usize>, c: Option<usize>, v: f64) {
    if let (Some(r), Some(c)) = (r, c) {
        sys.a[r * sys.dim + c] += v;
    }
}

fn node_row(n: NodeId) -> Option<usize> {
    n.0.checked_sub(1)
}

/// KCL columns of branch `k` (absolute row/column index) flowing a → b.
fn stamp_kcl(sys: &mut MnaSystem, k: usize, a: NodeId, b: NodeId) {
    add(sys, node_row(a), Some(k), 1.0);
    add(sys, node_row(b), Some(k), -1.0);
}

impl Circuit {
    /// Fixed-step transient analysis from t = 0 to `opts.t_stop` (s) with external n-port
    /// devices ([`CompanionDevice`], see the [module docs](self) for the stamp, the sign
    /// convention and the de-energised start).
    ///
    /// The circuit elements are integrated as in [`Circuit::transient`] (backward Euler in
    /// step 1, then `opts.method`); the devices use their own companion (R_eq, v_hist) in
    /// every step. The LU factors are computed once per (h, method) and reused.
    ///
    /// Errors ([`Error::InvalidParameter`]): those of [`Circuit::transient`], a device whose
    /// `ports` list is empty or does not match [`CompanionDevice::ports`], a port with an
    /// unknown node or equal terminals, an R_eq that is not n×n or not finite, a v_hist that
    /// does not have n finite entries. [`Error::SingularMatrix`] for a singular t = 0 or step
    /// system (see the module docs), [`Error::NonFinite`] for a non-finite solution, and
    /// every error of a device.
    pub fn transient_coupled(
        &self,
        opts: &TransientOptions,
        devices: &mut [CoupledDevice<'_>],
    ) -> Result<CoupledTransientResult> {
        self.transient_coupled_observed(opts, devices, &mut |_| Control::Continue)
    }

    /// [`Circuit::transient_coupled`] with a progress observer: `observer` is called after
    /// every accepted step with its [`Progress`] (`t` = `t_simulated` = the step's end time,
    /// `steps_accepted` = the step count, `period` = `shooting_iteration` = 0). Returning
    /// [`Control::Stop`] ends the run with [`Error::Cancelled`] (the devices keep the steps
    /// accepted so far). The observer runs on the caller's thread.
    ///
    /// Errors: those of [`Circuit::transient_coupled`], [`Error::NoConvergence`] when the
    /// Newton loop of a non-linear device does not converge in [`MAX_NEWTON_ITERATIONS`]
    /// solves, plus [`Error::Cancelled`].
    pub fn transient_coupled_observed(
        &self,
        opts: &TransientOptions,
        devices: &mut [CoupledDevice<'_>],
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<CoupledTransientResult> {
        self.validate()?;
        self.reject_switched()?;
        opts.validate()?;
        let n_nodes = self.node_count();
        for d in devices.iter() {
            let n = d.device.ports();
            if n == 0 || d.ports.len() != n {
                return Err(Error::InvalidParameter(format!(
                    "device {}: {} port bindings for a device with {n} ports (at least 1)",
                    d.name,
                    d.ports.len()
                )));
            }
            for &(a, b) in &d.ports {
                if a.0 > n_nodes || b.0 > n_nodes || a == b {
                    return Err(Error::InvalidParameter(format!(
                        "device {}: port nodes ({}, {}) must be different nodes in [0, {n_nodes}]",
                        d.name, a.0, b.0
                    )));
                }
            }
        }
        // First branch index of every device's ports, relative to a branch offset.
        let mut port_offset = Vec::with_capacity(devices.len());
        let mut n_ports = 0;
        for d in devices.iter() {
            port_offset.push(n_ports);
            n_ports += d.ports.len();
        }
        let steps = opts.steps();

        // t = 0: circuit as in `transient`, devices open (i_p = 0).
        let mode = match opts.initial {
            InitialCondition::Elements => DcMode::InitialCondition,
            InitialCondition::OperatingPoint => DcMode::OperatingPoint,
        };
        let (map0, nb0) = layout(self, mode == DcMode::InitialCondition);
        let mut sys0 = MnaSystem::new(n_nodes, nb0 + n_ports);
        for (e, br) in self.elements.iter().zip(&map0) {
            e.stamp_dc(&mut sys0, *br, 0.0, mode);
        }
        // Device ports count as galvanic connections for the isolated-winding references.
        let port_edges: Vec<(NodeId, NodeId)> = devices
            .iter()
            .flat_map(|d| d.ports.iter().copied())
            .collect();
        let mag = Magnetics::new(self, &port_edges);
        mag.stamp_refs(&mut sys0);
        for (d, off) in devices.iter().zip(&port_offset) {
            for (p, &(a, b)) in d.ports.iter().enumerate() {
                let k = sys0.branch_row(nb0 + off + p);
                stamp_kcl(&mut sys0, k, a, b);
                sys0.a[k * sys0.dim + k] = 1.0;
            }
        }
        let x0 = Lu::factor(sys0.a.clone(), sys0.dim)?.solve(&sys0.b)?;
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

        let (map, nb) = layout(self, false);
        let mut res = TransientResult {
            times: Vec::with_capacity(steps + 1),
            node_voltages: vec![Vec::with_capacity(steps + 1); n_nodes],
            branch_currents: vec![Vec::with_capacity(steps + 1); nb],
            branch_names: branch_names(self),
            factorizations: 0,
        };
        let mut port_currents: Vec<Vec<Vec<f64>>> = devices
            .iter()
            .map(|d| vec![Vec::with_capacity(steps + 1); d.ports.len()])
            .collect();
        let mut port_voltages = port_currents.clone();
        let record = |res: &mut TransientResult, t: f64, nodes: &[f64], branches: &[f64]| {
            res.times.push(t);
            for (w, v) in res.node_voltages.iter_mut().zip(nodes) {
                w.push(*v);
            }
            for (w, v) in res.branch_currents.iter_mut().zip(branches) {
                w.push(*v);
            }
        };
        let b0: Vec<f64> = map
            .iter()
            .zip(&map0)
            .filter_map(|(br, br0)| br.and(br0.map(|k| x0[sys0.branch_row(k)])))
            .collect();
        record(&mut res, 0.0, &x0[..n_nodes], &b0);
        for (di, d) in devices.iter().enumerate() {
            for (p, &(a, b)) in d.ports.iter().enumerate() {
                port_currents[di][p].push(0.0);
                port_voltages[di][p].push(sys0.voltage(&x0, a, b));
            }
        }

        // Device companion resistances for the fixed step h.
        let mut r_eq = Vec::with_capacity(devices.len());
        for d in devices.iter_mut() {
            let n = d.ports.len();
            let r = d.device.resistance(opts.h)?;
            check_r_eq(&d.name, n, &r)?;
            r_eq.push(r);
        }

        let nonlinear = devices.iter().any(|d| d.device.is_nonlinear());
        let mut newton_iterations = 0;
        let mut sys = MnaSystem::new(n_nodes, nb + n_ports);
        let mut lu: Option<(StepMethod, Lu)> = None;
        let ports: Vec<Vec<(NodeId, NodeId)>> = devices.iter().map(|d| d.ports.clone()).collect();
        // Stamps the circuit elements and the device ports with the companions `r_eq`.
        let stamp_matrix = |sys: &mut MnaSystem, method: StepMethod, r_eq: &[Vec<f64>]| {
            sys.a.iter_mut().for_each(|v| *v = 0.0);
            for (e, br) in self.elements.iter().zip(&map) {
                e.stamp_transient(sys, *br, opts.h, method);
            }
            mag.stamp_matrix(sys, &map, opts.h, method);
            for ((d, off), r) in ports.iter().zip(&port_offset).zip(r_eq) {
                let n = d.len();
                for (p, &(a, b)) in d.iter().enumerate() {
                    // v_a − v_b − Σ_q R_eq,pq·i_q = v_hist,p
                    let kp = sys.branch_row(nb + off + p);
                    stamp_kcl(sys, kp, a, b);
                    add(sys, Some(kp), node_row(a), 1.0);
                    add(sys, Some(kp), node_row(b), -1.0);
                    for q in 0..n {
                        let kq = sys.branch_row(nb + off + q);
                        add(sys, Some(kp), Some(kq), -r[p * n + q]);
                    }
                }
            }
        };
        for k in 1..=steps {
            let t = k as f64 * opts.h;
            let method = match (k, opts.method) {
                (1, _) => StepMethod::BackwardEuler,
                (_, IntegrationMethod::Trapezoidal) => StepMethod::Trapezoidal,
                (_, IntegrationMethod::Bdf2) => StepMethod::Bdf2,
            };
            // Right-hand side of the circuit elements (the same for every Newton solve).
            sys.b.iter_mut().for_each(|v| *v = 0.0);
            for ((e, br), s) in self.elements.iter().zip(&map).zip(&hist) {
                e.stamp_rhs(&mut sys, *br, t, opts.h, method, s);
            }
            mag.stamp_rhs(&mut sys, &map, opts.h, method, |j| &hist[j]);
            let b_circuit = sys.b.clone();
            let x = if !nonlinear {
                if lu.as_ref().map(|(m, _)| *m) != Some(method) {
                    stamp_matrix(&mut sys, method, &r_eq);
                    lu = Some((method, Lu::factor(sys.a.clone(), sys.dim)?));
                    res.factorizations += 1;
                }
                for (d, off) in devices.iter_mut().zip(&port_offset) {
                    let v_hist = d.device.history(t, opts.h)?;
                    check_v_hist(&d.name, d.ports.len(), &v_hist)?;
                    for (p, v) in v_hist.iter().enumerate() {
                        let kp = sys.branch_row(nb + off + p);
                        sys.b[kp] += v;
                    }
                }
                newton_iterations += 1;
                match lu.as_ref() {
                    Some((_, f)) => f.solve(&sys.b)?,
                    None => return Err(Error::SingularMatrix),
                }
            } else {
                let mut trial: Option<Vec<Vec<f64>>> = None;
                let mut x_last: Option<Vec<f64>> = None;
                let mut solves = 0;
                loop {
                    let mut lin_r = Vec::with_capacity(devices.len());
                    let mut all_converged = trial.is_some();
                    sys.b.copy_from_slice(&b_circuit);
                    for (di, (d, off)) in devices.iter_mut().zip(&port_offset).enumerate() {
                        let n = d.ports.len();
                        let lin = d.device.linearize(
                            t,
                            opts.h,
                            trial.as_ref().map(|c| c[di].as_slice()),
                        )?;
                        check_r_eq(&d.name, n, &lin.r_eq)?;
                        check_v_hist(&d.name, n, &lin.v_hist)?;
                        all_converged &= lin.converged;
                        for (p, v) in lin.v_hist.iter().enumerate() {
                            let kp = sys.branch_row(nb + off + p);
                            sys.b[kp] += v;
                        }
                        lin_r.push(lin.r_eq);
                    }
                    if all_converged {
                        if let Some(x) = x_last.take() {
                            break x;
                        }
                    }
                    if solves == MAX_NEWTON_ITERATIONS {
                        return Err(Error::NoConvergence {
                            iterations: MAX_NEWTON_ITERATIONS,
                        });
                    }
                    stamp_matrix(&mut sys, method, &lin_r);
                    let x = Lu::factor(sys.a.clone(), sys.dim)?.solve(&sys.b)?;
                    res.factorizations += 1;
                    solves += 1;
                    newton_iterations += 1;
                    if x.iter().any(|v| !v.is_finite()) {
                        return Err(Error::NonFinite("coupled Newton solve".into()));
                    }
                    trial = Some(
                        devices
                            .iter()
                            .zip(&port_offset)
                            .map(|(d, off)| {
                                (0..d.ports.len())
                                    .map(|p| x[sys.branch_row(nb + off + p)])
                                    .collect()
                            })
                            .collect(),
                    );
                    x_last = Some(x);
                }
            };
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
                    // Winding: y = v − R·i (inductive voltage).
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
            for (di, (d, off)) in devices.iter_mut().zip(&port_offset).enumerate() {
                let n = d.ports.len();
                let i: Vec<f64> = (0..n).map(|p| x[sys.branch_row(nb + off + p)]).collect();
                let v: Vec<f64> = d
                    .ports
                    .iter()
                    .map(|&(a, b)| sys.voltage(&x, a, b))
                    .collect();
                d.device.accept(t, opts.h, &i, &v)?;
                for p in 0..n {
                    port_currents[di][p].push(i[p]);
                    port_voltages[di][p].push(v[p]);
                }
            }
            record(&mut res, t, &x[..n_nodes], &x[n_nodes..n_nodes + nb]);
            let progress = Progress {
                t,
                t_simulated: t,
                period: 0,
                shooting_iteration: 0,
                steps_accepted: k,
            };
            if observer(progress) == Control::Stop {
                return Err(Error::Cancelled);
            }
        }
        Ok(CoupledTransientResult {
            transient: res,
            device_names: devices.iter().map(|d| d.name.clone()).collect(),
            port_currents,
            port_voltages,
            newton_iterations,
        })
    }
}

fn check_r_eq(name: &str, n: usize, r: &[f64]) -> Result<()> {
    if r.len() != n * n || r.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "device {name}: R_eq must be {n}×{n} finite values in Ω, got {} values",
            r.len()
        )));
    }
    Ok(())
}

fn check_v_hist(name: &str, n: usize, v_hist: &[f64]) -> Result<()> {
    if v_hist.len() != n || v_hist.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "device {name}: v_hist must be {n} finite values in V, got {v_hist:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Waveform;

    /// Lumped n-port inductance matrix L (H, row-major) with backward Euler:
    /// v = L·(i − i_old)/h, so R_eq = L/h and v_hist = −L·i_old/h.
    struct LumpedInductor {
        l: Vec<f64>,
        n: usize,
        i_old: Vec<f64>,
    }

    impl LumpedInductor {
        fn new(l: Vec<f64>, n: usize) -> Self {
            Self {
                l,
                n,
                i_old: vec![0.0; n],
            }
        }
    }

    impl CompanionDevice for LumpedInductor {
        fn ports(&self) -> usize {
            self.n
        }
        fn resistance(&mut self, h: f64) -> Result<Vec<f64>> {
            Ok(self.l.iter().map(|l| l / h).collect())
        }
        fn history(&mut self, _t: f64, h: f64) -> Result<Vec<f64>> {
            Ok((0..self.n)
                .map(|p| {
                    -(0..self.n)
                        .map(|q| self.l[p * self.n + q] * self.i_old[q])
                        .sum::<f64>()
                        / h
                })
                .collect())
        }
        fn accept(&mut self, _t: f64, _h: f64, i: &[f64], _v: &[f64]) -> Result<()> {
            self.i_old = i.to_vec();
            Ok(())
        }
    }

    fn opts(t_stop: f64, h: f64) -> TransientOptions {
        TransientOptions {
            t_stop,
            h,
            method: IntegrationMethod::Trapezoidal,
            initial: InitialCondition::Elements,
        }
    }

    /// V step into R + L: source node `n1`, inductor from `n2` to ground.
    fn rl(with_inductor: bool, v: f64, r: f64, l: f64) -> (Circuit, NodeId) {
        let mut c = Circuit::new();
        let n1 = c.add_node("in");
        let n2 = c.add_node("mid");
        c.voltage_source("V1", n1, NodeId::GROUND, Waveform::Dc { value: v });
        c.resistor("R1", n1, n2, r);
        if with_inductor {
            c.inductor("L1", n2, NodeId::GROUND, l, 0.0);
        }
        (c, n2)
    }

    #[test]
    fn lumped_inductor_device_matches_backward_euler_and_rl_closed_form() {
        let (v, r, l) = (10.0, 2.0, 1e-3);
        let tau = l / r;
        let h = tau / 200.0;
        let (c, n2) = rl(false, v, r, l);
        let mut dev = LumpedInductor::new(vec![l], 1);
        let mut devs = [CoupledDevice {
            name: "L".into(),
            ports: vec![(n2, NodeId::GROUND)],
            device: &mut dev,
        }];
        let o = opts(5.0 * tau, h);
        let res = c.transient_coupled(&o, &mut devs).unwrap();
        let i = &res.port_currents[0][0];
        // Step 1 of the built-in inductor is backward Euler as well: same value to 1e-12.
        let (cl, _) = rl(true, v, r, l);
        let built_in = cl.transient(&o).unwrap();
        let ib = built_in.current("L1").unwrap();
        assert_eq!(i[0], 0.0);
        assert!(
            (i[1] - ib[1]).abs() < 1e-12 * v / r,
            "{} vs {}",
            i[1],
            ib[1]
        );
        // Every step equals the backward Euler recursion of the built-in companion,
        // i_(n+1) = (V + (L/h)·i_n)/(R + L/h) (Vlach & Singhal ch. 13), to 1e-12.
        let mut ie = 0.0;
        for (k, ik) in i.iter().enumerate().skip(1) {
            ie = (v + l / h * ie) / (r + l / h);
            assert!((ik - ie).abs() < 1e-12 * v / r, "step {k}: {ik} vs {ie}");
        }
        // Closed form i(t) = V/R·(1 − e^(−t/τ)) within 1e-3 of V/R at h = τ/200.
        for (t, ik) in res.transient.times.iter().zip(i) {
            let exact = v / r * (1.0 - (-t / tau).exp());
            assert!(
                (ik - exact).abs() < 1e-3 * v / r,
                "t = {t}: {ik} vs {exact}"
            );
        }
        // Port voltage = node voltage, one factorisation per method (BE, trapezoidal).
        let vn = res.transient.voltage(n2);
        assert_eq!(res.port_voltages[0][0], vn);
        assert_eq!(res.transient.factorizations, 2);
        assert_eq!(res.device_names, vec!["L".to_string()]);
    }

    #[test]
    fn coupled_inductor_two_port_matches_transformer_step_response() {
        // Primary: V step, R1, L1; secondary: L2 loaded with R2; mutual M (k = 0.8).
        // State equation L·di/dt = −R·i + (V, 0)ᵀ with L = [[L1, M], [M, L2]],
        // R = diag(R1, R2); closed form by the eigen-decomposition of A = −L⁻¹R:
        // i(t) = Σ_m c_m·e^(λ_m t)·x_m + i_∞ with i_∞ = (V/R1, 0).
        let (v, r1, r2) = (5.0, 1.0, 4.0);
        let (l1, l2): (f64, f64) = (2e-3, 8e-3);
        let m = 0.8 * (l1 * l2).sqrt();
        let mut c = Circuit::new();
        let p = c.add_node("p");
        let pm = c.add_node("pm");
        let s = c.add_node("s");
        c.voltage_source("V1", p, NodeId::GROUND, Waveform::Dc { value: v });
        c.resistor("R1", p, pm, r1);
        c.resistor("R2", s, NodeId::GROUND, r2);
        let mut dev = LumpedInductor::new(vec![l1, m, m, l2], 2);
        let mut devs = [CoupledDevice {
            name: "T".into(),
            // Secondary port s → ground: KCL at s gives v_s = −R2·i_2.
            ports: vec![(pm, NodeId::GROUND), (s, NodeId::GROUND)],
            device: &mut dev,
        }];
        // Time constants: eigenvalues of −L⁻¹R.
        let det = l1 * l2 - m * m;
        // A = −L⁻¹R = −1/det·[[L2·R1, −M·R2], [−M·R1, L1·R2]].
        let a11 = -l2 * r1 / det;
        let a12 = m * r2 / det;
        let a21 = m * r1 / det;
        let a22 = -l1 * r2 / det;
        let tr = a11 + a22;
        let dd = a11 * a22 - a12 * a21;
        let disc = (tr * tr / 4.0 - dd).sqrt();
        let (lam1, lam2) = (tr / 2.0 + disc, tr / 2.0 - disc);
        let tau_fast = -1.0 / lam2;
        let h = tau_fast / 400.0;
        let t_stop = 5.0 / -lam1;
        let res = c.transient_coupled(&opts(t_stop, h), &mut devs).unwrap();
        // Eigenvectors x_m = (a12, λ_m − a11); i(0) = 0 → c1·x1 + c2·x2 = −i_∞.
        let (x1, x2) = ([a12, lam1 - a11], [a12, lam2 - a11]);
        let i_inf = [v / r1, 0.0];
        let det_x = x1[0] * x2[1] - x2[0] * x1[1];
        let c1 = (-i_inf[0] * x2[1] + x2[0] * i_inf[1]) / det_x;
        let c2 = (-x1[0] * i_inf[1] + i_inf[0] * x1[1]) / det_x;
        let scale = v / r1;
        let mut peak2: f64 = 0.0;
        for (k, &t) in res.transient.times.iter().enumerate() {
            let e1 = (lam1 * t).exp();
            let e2 = (lam2 * t).exp();
            let ex1 = c1 * e1 * x1[0] + c2 * e2 * x2[0] + i_inf[0];
            let ex2 = c1 * e1 * x1[1] + c2 * e2 * x2[1] + i_inf[1];
            let i1 = res.port_currents[0][0][k];
            let i2 = res.port_currents[0][1][k];
            assert!((i1 - ex1).abs() < 2e-3 * scale, "t = {t}: i1 {i1} vs {ex1}");
            assert!((i2 - ex2).abs() < 2e-3 * scale, "t = {t}: i2 {i2} vs {ex2}");
            peak2 = peak2.max(ex2.abs());
        }
        // The secondary really carries current (a coupling sign error would not).
        assert!(peak2 > 0.1 * scale, "{peak2}");
        // Secondary port voltage v_s = −R2·i_2 (KCL at s).
        for k in 0..res.transient.times.len() {
            let vs = res.port_voltages[0][1][k];
            assert!((vs + r2 * res.port_currents[0][1][k]).abs() < 1e-9 * v);
        }
    }

    /// Saturating lumped inductor ψ(i) = L0·I_s·tanh(i/I_s) (Wb) with backward Euler,
    /// linearised by Newton: R_eq = ψ'(i*)/h, v_hist = (ψ(i*) − ψ'(i*)·i* − ψ_old)/h.
    struct SaturatingInductor {
        l0: f64,
        i_s: f64,
        psi_old: f64,
        i_star: f64,
        linearizations: usize,
    }

    impl SaturatingInductor {
        fn psi(&self, i: f64) -> f64 {
            self.l0 * self.i_s * (i / self.i_s).tanh()
        }
        fn dpsi(&self, i: f64) -> f64 {
            self.l0 / (i / self.i_s).cosh().powi(2)
        }
    }

    impl CompanionDevice for SaturatingInductor {
        fn ports(&self) -> usize {
            1
        }
        fn resistance(&mut self, h: f64) -> Result<Vec<f64>> {
            Ok(vec![self.dpsi(self.i_star) / h])
        }
        fn history(&mut self, _t: f64, h: f64) -> Result<Vec<f64>> {
            let i = self.i_star;
            Ok(vec![(self.psi(i) - self.dpsi(i) * i - self.psi_old) / h])
        }
        fn accept(&mut self, _t: f64, _h: f64, i: &[f64], _v: &[f64]) -> Result<()> {
            self.psi_old = self.psi(i[0]);
            self.i_star = i[0];
            Ok(())
        }
        fn is_nonlinear(&self) -> bool {
            true
        }
        fn linearize(&mut self, t: f64, h: f64, currents: Option<&[f64]>) -> Result<Linearization> {
            self.linearizations += 1;
            let converged = match currents {
                Some(i) => {
                    let c = (i[0] - self.i_star).abs() <= 1e-13 * i[0].abs().max(1e-3);
                    self.i_star = i[0];
                    c
                }
                None => false,
            };
            Ok(Linearization {
                r_eq: self.resistance(h)?,
                v_hist: self.history(t, h)?,
                converged,
            })
        }
    }

    #[test]
    fn saturating_inductor_newton_matches_scalar_backward_euler() {
        // V step on R + saturating L. Reference: the scalar backward-Euler recursion
        // ψ(i_k) + h·R·i_k = ψ(i_(k−1)) + h·V solved by bisection (monotone in i_k), with
        // the closed-form ψ(i) = L0·I_s·tanh(i/I_s). Trapezoidal is used for the circuit
        // elements after step 1, but the only reactive element is the device (BE), so the
        // recursion is exact for every step.
        let (v, r, l0, i_s) = (10.0, 1.0, 1e-3, 2.0);
        let h = 2e-5;
        let (c, n2) = rl(false, v, r, l0);
        let mut dev = SaturatingInductor {
            l0,
            i_s,
            psi_old: 0.0,
            i_star: 0.0,
            linearizations: 0,
        };
        let mut seen = Vec::new();
        let res = {
            let mut devs = [CoupledDevice {
                name: "Lsat".into(),
                ports: vec![(n2, NodeId::GROUND)],
                device: &mut dev,
            }];
            c.transient_coupled_observed(&opts(2e-3, h), &mut devs, &mut |p| {
                seen.push(p.steps_accepted);
                Control::Continue
            })
            .unwrap()
        };
        let psi = |i: f64| l0 * i_s * (i / i_s).tanh();
        let mut i_ref = 0.0_f64;
        let i = &res.port_currents[0][0];
        for (k, ik) in i.iter().enumerate().skip(1) {
            let target = psi(i_ref) + h * v;
            let (mut lo, mut hi) = (i_ref, v / r);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if psi(mid) + h * r * mid < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            i_ref = 0.5 * (lo + hi);
            assert!(
                (ik - i_ref).abs() < 1e-9 * v / r,
                "step {k}: {ik} vs {i_ref}"
            );
        }
        // It saturates: the final current is close to V/R, far above I_s.
        assert!(*i.last().unwrap() > 0.99 * v / r);
        // Newton: more than one solve per step on average, quadratic convergence keeps it
        // small; one progress call per step.
        let steps = i.len() - 1;
        assert!(res.newton_iterations > steps && res.newton_iterations < 6 * steps);
        assert_eq!(seen, (1..=steps).collect::<Vec<_>>());
        assert!(dev.linearizations >= res.newton_iterations);
        // Cancellation.
        let mut dev2 = SaturatingInductor {
            l0,
            i_s,
            psi_old: 0.0,
            i_star: 0.0,
            linearizations: 0,
        };
        let mut devs = [CoupledDevice {
            name: "Lsat".into(),
            ports: vec![(n2, NodeId::GROUND)],
            device: &mut dev2,
        }];
        assert_eq!(
            c.transient_coupled_observed(&opts(2e-3, h), &mut devs, &mut |p| {
                if p.steps_accepted >= 3 {
                    Control::Stop
                } else {
                    Control::Continue
                }
            })
            .unwrap_err(),
            Error::Cancelled
        );
    }

    #[test]
    fn bad_bindings_are_errors() {
        let (c, n2) = rl(false, 1.0, 1.0, 1e-3);
        let mut dev = LumpedInductor::new(vec![1e-3], 1);
        let o = opts(1e-3, 1e-5);
        for ports in [
            vec![],
            vec![(n2, n2)],
            vec![(n2, NodeId(9))],
            vec![(n2, NodeId::GROUND), (n2, NodeId::GROUND)],
        ] {
            let mut devs = [CoupledDevice {
                name: "L".into(),
                ports,
                device: &mut dev,
            }];
            assert!(matches!(
                c.transient_coupled(&o, &mut devs),
                Err(Error::InvalidParameter(_))
            ));
        }
        // A wrong R_eq size.
        let mut bad = LumpedInductor::new(vec![1e-3, 0.0], 1);
        let mut devs = [CoupledDevice {
            name: "L".into(),
            ports: vec![(n2, NodeId::GROUND)],
            device: &mut bad,
        }];
        assert!(c.transient_coupled(&o, &mut devs).is_err());
        // A node reached only through the device is undetermined at t = 0 (device open).
        let mut c2 = Circuit::new();
        let a = c2.add_node("a");
        c2.current_source("I", NodeId::GROUND, a, Waveform::Dc { value: 0.0 });
        let mut devs = [CoupledDevice {
            name: "L".into(),
            ports: vec![(a, NodeId::GROUND)],
            device: &mut dev,
        }];
        assert_eq!(
            c2.transient_coupled(&o, &mut devs).unwrap_err(),
            Error::SingularMatrix
        );
        // Without devices it is the plain transient.
        let (cl, _) = rl(true, 1.0, 1.0, 1e-3);
        let plain = cl.transient(&o).unwrap();
        let coupled = cl.transient_coupled(&o, &mut []).unwrap();
        assert_eq!(coupled.transient, plain);
    }
}
