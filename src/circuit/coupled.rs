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
//! **Start.** Devices start de-energised (all port currents 0 at t = 0). In the t = 0 solve
//! they are open circuits (branch row i_p = 0); the circuit elements start as in
//! [`Circuit::transient`] ([`InitialCondition`]). A node that is connected only through
//! device ports (and capacitors or current sources) therefore has no defined voltage at
//! t = 0 and gives [`Error::SingularMatrix`].

use serde::{Deserialize, Serialize};

use super::analysis::{branch_names, layout};
use super::lu::Lu;
use super::stamp::{alpha, beta, DcMode, History, MnaSystem, StepMethod};
use super::{
    Circuit, ElementKind, InitialCondition, IntegrationMethod, NodeId, TransientOptions,
    TransientResult,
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
}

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
                    (ElementKind::Inductor { .. }, Some(br)) => x0[sys0.branch_row(*br)],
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
            if r.len() != n * n || r.iter().any(|v| !v.is_finite()) {
                return Err(Error::InvalidParameter(format!(
                    "device {}: R_eq must be {n}×{n} finite values in Ω, got {} values",
                    d.name,
                    r.len()
                )));
            }
            r_eq.push(r);
        }

        let mut sys = MnaSystem::new(n_nodes, nb + n_ports);
        let mut lu: Option<(StepMethod, Lu)> = None;
        for k in 1..=steps {
            let t = k as f64 * opts.h;
            let method = match (k, opts.method) {
                (1, _) => StepMethod::BackwardEuler,
                (_, IntegrationMethod::Trapezoidal) => StepMethod::Trapezoidal,
                (_, IntegrationMethod::Bdf2) => StepMethod::Bdf2,
            };
            if lu.as_ref().map(|(m, _)| *m) != Some(method) {
                sys.a.iter_mut().for_each(|v| *v = 0.0);
                for (e, br) in self.elements.iter().zip(&map) {
                    e.stamp_transient(&mut sys, *br, opts.h, method);
                }
                for ((d, off), r) in devices.iter().zip(&port_offset).zip(&r_eq) {
                    let n = d.ports.len();
                    for (p, &(a, b)) in d.ports.iter().enumerate() {
                        // v_a − v_b − Σ_q R_eq,pq·i_q = v_hist,p
                        let kp = sys.branch_row(nb + off + p);
                        stamp_kcl(&mut sys, kp, a, b);
                        add(&mut sys, Some(kp), node_row(a), 1.0);
                        add(&mut sys, Some(kp), node_row(b), -1.0);
                        for q in 0..n {
                            let kq = sys.branch_row(nb + off + q);
                            add(&mut sys, Some(kp), Some(kq), -r[p * n + q]);
                        }
                    }
                }
                lu = Some((method, Lu::factor(sys.a.clone(), sys.dim)?));
                res.factorizations += 1;
            }
            sys.b.iter_mut().for_each(|v| *v = 0.0);
            for ((e, br), s) in self.elements.iter().zip(&map).zip(&hist) {
                e.stamp_rhs(&mut sys, *br, t, opts.h, method, s);
            }
            for (d, off) in devices.iter_mut().zip(&port_offset) {
                let n = d.ports.len();
                let v_hist = d.device.history(t, opts.h)?;
                if v_hist.len() != n || v_hist.iter().any(|v| !v.is_finite()) {
                    return Err(Error::InvalidParameter(format!(
                        "device {}: v_hist must be {n} finite values in V, got {:?}",
                        d.name, v_hist
                    )));
                }
                for (p, v) in v_hist.iter().enumerate() {
                    let kp = sys.branch_row(nb + off + p);
                    sys.b[kp] += v;
                }
            }
            let x = match lu.as_ref() {
                Some((_, f)) => f.solve(&sys.b)?,
                None => return Err(Error::SingularMatrix),
            };
            for ((e, br), s) in self.elements.iter().zip(&map).zip(hist.iter_mut()) {
                let (x_new, k_el) = match (&e.kind, br) {
                    (ElementKind::Capacitor { c, .. }, _) => (sys.voltage(&x, e.a, e.b), *c),
                    (ElementKind::Inductor { l, .. }, Some(br)) => (x[sys.branch_row(*br)], *l),
                    _ => continue,
                };
                let y_new = alpha(method, k_el, opts.h) * x_new - beta(method, k_el, opts.h, s);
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
        }
        Ok(CoupledTransientResult {
            transient: res,
            device_names: devices.iter().map(|d| d.name.clone()).collect(),
            port_currents,
            port_voltages,
        })
    }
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
