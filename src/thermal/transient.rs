//! Transient (time-domain) thermal simulation for a piecewise-constant heat input.
//!
//! [`ThermalTransient`] holds a thermal model and its state and advances it by one time step
//! `h` (s) with constant losses (W) and constant ambient temperature (°C) during the step
//! (zero-order hold). The caller evaluates the losses between steps with the current junction
//! temperatures, which is how [`crate::mission::simulate_mission`] couples losses and
//! temperature.
//!
//! # Models
//!
//! - **Foster chain** ([`ThermalTransient::foster`]): one heat source, `T_j = T_a + Σ θ_i`
//!   with `τ_i·dθ_i/dt = −θ_i + R_i·P`. The update over a step with constant `P` is exact:
//!   `θ_i ← θ_i·e^{−h/τ_i} + R_i·P·(1 − e^{−h/τ_i})` (solution of the linear first-order ODE).
//!   The Foster states are not physical temperatures; a change of the ambient temperature
//!   reaches the junction at once (the datasheet convention `T_j = T_a + P·Z_th`).
//! - **RC network** ([`ThermalTransient::network`], [`ThermalTransient::cauer`],
//!   [`ThermalTransient::shared_heatsink`]): absolute node temperatures `T` (°C) obey
//!   `C·dT/dt = −G·T + b·T_a + P`, with the diagonal heat capacities `C` (J/K), the nodal
//!   conductance matrix `G` (W/K), the conductances to ambient `b` (W/K) and the injected heat
//!   `P` (W). Heat capacities refer to the thermal reference, so the ambient temperature acts
//!   through the resistances to ambient only.
//!
//! # Massless nodes
//!
//! Nodes without heat capacity (index set `m`, capacitive nodes `d`) are eliminated each step
//! by the Schur complement (Kron reduction): `T_m = G_mm⁻¹·(s_m − G_md·T_d)` with
//! `s = b·T_a + P`, which leaves `C_d·dT_d/dt = −G_r·T_d + u` with
//! `G_r = G_dd − G_dm·G_mm⁻¹·G_md` and `u = s_d − G_dm·G_mm⁻¹·s_m`.
//!
//! # Schemes for networks ([`ThermalScheme`])
//!
//! - `Exponential` (default): exact zero-order-hold discretisation by the modal decomposition
//!   of the symmetric matrix `J = C^{−1/2}·G_r·C^{−1/2} = Q·Λ·Qᵀ`: with `y = C^{1/2}·T_d`,
//!   `y ← Q·(e^{−Λh}·Qᵀy + Λ⁻¹(1 − e^{−Λh})·Qᵀ·C^{−1/2}·u)` (K. Ogata, "Discrete-Time Control
//!   Systems", 2nd ed., §5-3, discretisation of continuous state equations). Exact for any
//!   step, unconditionally stable and without ringing. Needs a path to ambient from every
//!   capacitive node (`G_r` positive definite).
//! - `Trapezoidal`: `(C/h + G_r/2)·T' = (C/h − G_r/2)·T + u`, second order, A-stable but not
//!   L-stable: modes with `τ ≪ h` ring (alternate sign) after a loss change.
//! - `BackwardEuler`: `(C/h + G_r)·T' = (C/h)·T + u`, first order, L-stable.
//!
//! (Implicit schemes: E. Hairer, G. Wanner, "Solving Ordinary Differential Equations II",
//! §IV.3.) The implicit matrices are symmetric positive definite and are factorised by
//! Cholesky once per step size.

use serde::{Deserialize, Serialize};

use super::cauer::jacobi_eigen;
use super::network::{check_t_ambient, ThermalMatrices};
use super::{Cauer, Foster, FosterElement, SharedHeatsink, ThermalNetwork};
use crate::{Error, Result};

/// Time integration scheme of a network model (a Foster chain is always updated exactly).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ThermalScheme {
    /// Exact update for piecewise-constant input (modal matrix exponential). Default.
    #[default]
    Exponential,
    /// Trapezoidal rule (second order, A-stable; fast modes ring when `h ≫ τ`).
    Trapezoidal,
    /// Backward Euler (first order, L-stable).
    BackwardEuler,
}

/// A thermal model with its state, advanced step by step (see the module docs).
#[derive(Debug, Clone)]
pub struct ThermalTransient {
    model: Model,
}

#[derive(Debug, Clone)]
enum Model {
    Foster {
        elements: Vec<FosterElement>,
        /// Temperature rise of each element in K.
        theta: Vec<f64>,
        /// Last ambient temperature in °C.
        t_a: f64,
        /// Step size (bits) and per-element decay `e^{−h/τ}` and gain `1 − e^{−h/τ}`.
        cache: Option<(u64, Vec<(f64, f64)>)>,
    },
    Network(Box<NetModel>),
}

#[derive(Debug, Clone)]
struct NetModel {
    n: usize,
    sources: Vec<usize>,
    scheme: ThermalScheme,
    dyn_idx: Vec<usize>,
    alg_idx: Vec<usize>,
    /// Heat capacities of the capacitive nodes in J/K.
    c: Vec<f64>,
    /// Reduced conductance matrix G_r (d × d, row-major) in W/K.
    gr: Vec<f64>,
    /// G_dm·G_mm⁻¹ (d × m), dimensionless.
    e: Vec<f64>,
    /// G_mm⁻¹ (m × m) in K/W.
    w: Vec<f64>,
    /// G_md (m × d) in W/K.
    g_md: Vec<f64>,
    /// Full G (n × n) for the steady state, in W/K.
    g: Vec<f64>,
    /// Conductance to ambient per node in W/K.
    b: Vec<f64>,
    /// Constant heat per node in W, with that of the fixed temperatures.
    idle: Vec<f64>,
    /// Modal data of J for the exponential scheme: eigenvalues (1/s) and Q (d × d).
    modal: Option<(Vec<f64>, Vec<f64>)>,
    /// Step size (bits) and its prepared update.
    cache: Option<(u64, StepCache)>,
    /// Node temperatures in °C.
    t: Vec<f64>,
}

#[derive(Debug, Clone)]
enum StepCache {
    /// Per mode: decay `e^{−λh}` and gain `(1 − e^{−λh})/λ` (s).
    Exp(Vec<(f64, f64)>),
    /// Cholesky factor of the implicit matrix (lower, d × d).
    Implicit(Vec<f64>),
}

fn check_h(h: f64) -> Result<()> {
    if h.is_finite() && h > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "time step h = {h} s must be finite and > 0"
        )))
    }
}

/// Cholesky factorisation `A = L·Lᵀ` of a symmetric positive definite row-major `n × n`
/// matrix (Golub/Van Loan §4.2). A non-positive pivot gives [`Error::SingularMatrix`].
fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    let scale = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if !(d.is_finite() && d > 1e-14 * scale) {
            return Err(Error::SingularMatrix);
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / d;
        }
    }
    Ok(l)
}

/// Solves `L·Lᵀ·x = b` in place.
fn cholesky_solve(l: &[f64], n: usize, x: &mut [f64]) {
    for i in 0..n {
        let mut s = x[i];
        for k in 0..i {
            s -= l[i * n + k] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for k in i + 1..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
}

/// Row-major sub-matrix `a[rows, cols]` of an `n`-column matrix.
fn sub(a: &[f64], n: usize, rows: &[usize], cols: &[usize]) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows.len() * cols.len());
    for &r in rows {
        for &c in cols {
            out.push(a[r * n + c]);
        }
    }
    out
}

impl ThermalTransient {
    /// One heat source on a Foster chain from junction to ambient (e.g. a datasheet Z_th,ja
    /// fit). Exact update, see the module docs. Starts at ambient (all `θ_i = 0`) with
    /// `T_a = 25 °C` until [`Self::reset`] or [`Self::step`] sets it.
    pub fn foster(foster: &Foster) -> Result<Self> {
        foster.validate()?;
        Ok(Self {
            model: Model::Foster {
                elements: foster.elements.clone(),
                theta: vec![0.0; foster.elements.len()],
                t_a: 25.0,
                cache: None,
            },
        })
    }

    /// One heat source at the first node of a Cauer ladder (junction), last resistance to
    /// ambient. Node `k` of the result is stage `k`.
    pub fn cauer(cauer: &Cauer, scheme: ThermalScheme) -> Result<Self> {
        cauer.validate()?;
        let n = cauer.elements.len();
        if n == 0 {
            return Err(Error::InvalidParameter(
                "Cauer ladder needs at least one stage".into(),
            ));
        }
        let mut net = ThermalNetwork::new(n);
        for (k, e) in cauer.elements.iter().enumerate() {
            let to = if k + 1 < n { Some(k + 1) } else { None };
            net.add_resistance(Some(k), to, e.r)?;
            net.add_capacitance(k, e.c)?;
        }
        Self::network(&net, &[0], scheme)
    }

    /// Several devices on a shared heat sink with a lumped heat-sink capacity `c_sink` in J/K
    /// (finite, `≥ 0`), built by [`SharedHeatsink::transient_network`] (node numbering there).
    /// Heat source `k` is device `k`.
    pub fn shared_heatsink(
        heatsink: &SharedHeatsink,
        c_sink: f64,
        scheme: ThermalScheme,
    ) -> Result<Self> {
        let net = heatsink.transient_network(c_sink)?;
        let sources: Vec<usize> = (0..heatsink.devices.len()).collect();
        Self::network(&net, &sources, scheme)
    }

    /// A general RC network ([`ThermalNetwork`] with heat capacities from
    /// [`ThermalNetwork::add_capacitance`]); heat source `k` injects at node `sources[k]` and
    /// its "junction" temperature is that node's temperature. At least one source.
    ///
    /// Errors: [`Error::InvalidParameter`] for a bad node index or network; for massless nodes
    /// without a path to a capacitive node or ambient, and for the exponential scheme also for
    /// capacitive nodes without a path to ambient, [`Error::SingularMatrix`].
    pub fn network(net: &ThermalNetwork, sources: &[usize], scheme: ThermalScheme) -> Result<Self> {
        let ThermalMatrices {
            g,
            b,
            s: idle,
            c: c_all,
        } = net.assemble()?;
        let n = net.node_count();
        if n == 0 || sources.is_empty() {
            return Err(Error::InvalidParameter(
                "transient thermal network needs at least one node and one heat source".into(),
            ));
        }
        if let Some(s) = sources.iter().find(|&&s| s >= n) {
            return Err(Error::InvalidParameter(format!(
                "heat source node {s} out of range (network has {n} nodes)"
            )));
        }
        let dyn_idx: Vec<usize> = (0..n).filter(|&i| c_all[i] > 0.0).collect();
        let alg_idx: Vec<usize> = (0..n).filter(|&i| c_all[i] == 0.0).collect();
        let (d, m) = (dyn_idx.len(), alg_idx.len());
        let c: Vec<f64> = dyn_idx.iter().map(|&i| c_all[i]).collect();

        // W = G_mm⁻¹ by Cholesky (column by column).
        let mut w = vec![0.0; m * m];
        if m > 0 {
            let l = cholesky(&sub(&g, n, &alg_idx, &alg_idx), m)?;
            for j in 0..m {
                let mut col = vec![0.0; m];
                col[j] = 1.0;
                cholesky_solve(&l, m, &mut col);
                for i in 0..m {
                    w[i * m + j] = col[i];
                }
            }
        }
        let g_dm = sub(&g, n, &dyn_idx, &alg_idx);
        let g_md = sub(&g, n, &alg_idx, &dyn_idx);
        let mut e = vec![0.0; d * m];
        for i in 0..d {
            for j in 0..m {
                e[i * m + j] = (0..m).map(|k| g_dm[i * m + k] * w[k * m + j]).sum();
            }
        }
        let mut gr = sub(&g, n, &dyn_idx, &dyn_idx);
        for i in 0..d {
            for j in 0..d {
                gr[i * d + j] -= (0..m).map(|k| e[i * m + k] * g_md[k * d + j]).sum::<f64>();
            }
        }
        // Symmetrise against rounding (G_r is symmetric in exact arithmetic).
        for i in 0..d {
            for j in i + 1..d {
                let s = 0.5 * (gr[i * d + j] + gr[j * d + i]);
                gr[i * d + j] = s;
                gr[j * d + i] = s;
            }
        }
        let modal = if scheme == ThermalScheme::Exponential && d > 0 {
            let jm: Vec<Vec<f64>> = (0..d)
                .map(|i| {
                    (0..d)
                        .map(|j| gr[i * d + j] / (c[i] * c[j]).sqrt())
                        .collect()
                })
                .collect();
            let (lambda, v) = jacobi_eigen(jm)?;
            let q: Vec<f64> = v.into_iter().flatten().collect();
            Some((lambda, q))
        } else {
            None
        };
        let mut model = NetModel {
            n,
            sources: sources.to_vec(),
            scheme,
            dyn_idx,
            alg_idx,
            c,
            gr,
            e,
            w,
            g_md,
            g,
            b,
            idle,
            modal,
            cache: None,
            t: vec![25.0; n],
        };
        model.reset(25.0);
        Ok(Self {
            model: Model::Network(Box::new(model)),
        })
    }

    /// Number of heat sources (devices); the length of the loss vector of [`Self::step`].
    pub fn source_count(&self) -> usize {
        match &self.model {
            Model::Foster { .. } => 1,
            Model::Network(m) => m.sources.len(),
        }
    }

    /// Number of physical nodes whose temperatures [`Self::node_temperatures`] reports (0 for
    /// a Foster chain, whose states are not physical temperatures).
    pub fn node_count(&self) -> usize {
        match &self.model {
            Model::Foster { .. } => 0,
            Model::Network(m) => m.n,
        }
    }

    /// Junction temperature of every heat source in °C.
    pub fn t_j(&self) -> Vec<f64> {
        match &self.model {
            Model::Foster { theta, t_a, .. } => vec![t_a + theta.iter().sum::<f64>()],
            Model::Network(m) => m.sources.iter().map(|&s| m.t[s]).collect(),
        }
    }

    /// Temperature of every network node in °C (empty for a Foster chain).
    pub fn node_temperatures(&self) -> &[f64] {
        match &self.model {
            Model::Foster { .. } => &[],
            Model::Network(m) => &m.t,
        }
    }

    /// Sets the state to thermal equilibrium with the ambient temperature `t_ambient` in °C
    /// (finite, above −273.15 °C): every node (Foster: `T_j`) at `t_ambient`.
    pub fn reset(&mut self, t_ambient: f64) -> Result<()> {
        check_t_ambient(t_ambient)?;
        match &mut self.model {
            Model::Foster { theta, t_a, .. } => {
                theta.iter_mut().for_each(|x| *x = 0.0);
                *t_a = t_ambient;
            }
            Model::Network(m) => m.reset(t_ambient),
        }
        Ok(())
    }

    /// Sets the state to the steady state for constant losses `losses[k]` in W (one per heat
    /// source, finite) at ambient temperature `t_ambient` in °C. For a network every node
    /// needs a path to ambient ([`Error::SingularMatrix`] otherwise).
    pub fn set_steady_state(&mut self, losses: &[f64], t_ambient: f64) -> Result<()> {
        check_t_ambient(t_ambient)?;
        self.check_losses(losses)?;
        match &mut self.model {
            Model::Foster {
                elements,
                theta,
                t_a,
                ..
            } => {
                for (th, e) in theta.iter_mut().zip(elements.iter()) {
                    *th = e.r * losses[0];
                }
                *t_a = t_ambient;
            }
            Model::Network(m) => {
                let s = m.source_vector(losses, t_ambient);
                let l = cholesky(&m.g, m.n)?;
                let mut t = s;
                cholesky_solve(&l, m.n, &mut t);
                if t.iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite("steady-state node temperature".into()));
                }
                m.t = t;
            }
        }
        Ok(())
    }

    /// True if a pulse of energy in the heat source `k` raises its junction by a finite temperature
    /// ([`Self::add_energy`]): its node has a heat capacity (always for a Foster chain).
    pub fn stores_energy(&self, k: usize) -> bool {
        match &self.model {
            Model::Foster { .. } => k == 0,
            Model::Network(m) => m.sources.get(k).is_some_and(|s| m.dyn_idx.contains(s)),
        }
    }

    /// Adds the energies `e[k]` in J (one per heat source, finite) at one instant, e.g. of a switching
    /// edge that is short against every thermal time constant: the limit of [`Self::step`] for
    /// P = E/h and h → 0. A node with the heat capacity C rises by E/C, element i of a Foster chain
    /// by E·R_i/τ_i. The temperatures of massless nodes follow with the next step.
    ///
    /// Errors: [`Error::InvalidParameter`] for a wrong number of energies, one that is not finite, or
    /// an energy ≠ 0 into a massless node ([`Self::stores_energy`]).
    pub fn add_energy(&mut self, e: &[f64]) -> Result<()> {
        self.check_losses(e)?;
        if let Some(k) = (0..e.len()).find(|&k| e[k] != 0.0 && !self.stores_energy(k)) {
            return Err(Error::InvalidParameter(format!(
                "heat source {k}: a node without heat capacity cannot take the energy {} J at one \
                 instant",
                e[k]
            )));
        }
        match &mut self.model {
            Model::Foster {
                elements, theta, ..
            } => {
                for (th, x) in theta.iter_mut().zip(elements.iter()) {
                    *th += e[0] * x.r / x.tau;
                }
            }
            Model::Network(m) => {
                for (&node, &e) in m.sources.iter().zip(e) {
                    if let Some(i) = m.dyn_idx.iter().position(|&d| d == node) {
                        m.t[node] += e / m.c[i];
                    }
                }
            }
        }
        Ok(())
    }

    /// Sets the state at the start of a period of length `period` in s (finite, > 0) that repeats: after
    /// it the temperatures are those at its start. `run` advances the model by one period with the
    /// losses of the period, which do not depend on the temperatures; it is called once.
    ///
    /// The model is linear, x(T) = M·x(0) + c with M = e^(−A·T). From any start x the periodic one is
    /// x + (I − M)⁻¹·(x(T) − x), solved per mode with 1 − e^(−λT), which stays exact for time
    /// constants far above the period (a heat sink of minutes against a switching period). It starts
    /// from the present state; begin with [`Self::set_steady_state`] of the mean losses for the smallest
    /// rounding.
    ///
    /// Errors: [`Error::InvalidParameter`] for `period`; [`Error::Unsupported`] for a network without
    /// [`ThermalScheme::Exponential`]; [`Error::NonFinite`]; those of `run`.
    pub fn set_periodic_state(
        &mut self,
        period: f64,
        run: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        check_h(period)?;
        let mut end = self.clone();
        run(&mut end)?;
        let finite = match (&mut self.model, &end.model) {
            (
                Model::Foster {
                    elements,
                    theta,
                    t_a,
                    ..
                },
                Model::Foster {
                    theta: after,
                    t_a: t_after,
                    ..
                },
            ) => {
                for ((th, e), a) in theta.iter_mut().zip(elements.iter()).zip(after) {
                    *th -= (a - *th) / (-period / e.tau).exp_m1();
                }
                *t_a = *t_after;
                theta.iter().all(|x| x.is_finite())
            }
            (Model::Network(m), Model::Network(after)) => {
                let d = m.dyn_idx.len();
                if d > 0 {
                    let Some((lambda, q)) = &m.modal else {
                        return Err(Error::Unsupported(
                            "the periodic state of a thermal network without the exponential scheme"
                                .into(),
                        ));
                    };
                    let sc: Vec<f64> = m.c.iter().map(|c| c.sqrt()).collect();
                    let change: Vec<f64> = (0..d)
                        .map(|i| sc[i] * (after.t[m.dyn_idx[i]] - m.t[m.dyn_idx[i]]))
                        .collect();
                    let z: Vec<f64> = (0..d)
                        .map(|j| {
                            let zj: f64 = (0..d).map(|i| q[i * d + j] * change[i]).sum();
                            -zj / (-period * lambda[j]).exp_m1()
                        })
                        .collect();
                    for i in 0..d {
                        let step: f64 = (0..d).map(|j| q[i * d + j] * z[j]).sum();
                        m.t[m.dyn_idx[i]] += step / sc[i];
                    }
                }
                m.t.iter().all(|x| x.is_finite())
            }
            _ => false,
        };
        if finite {
            Ok(())
        } else {
            Err(Error::NonFinite("periodic thermal state".into()))
        }
    }

    /// Sets the temperatures of the nodes of a network in °C (one per node, finite, above −273.15 °C),
    /// e.g. to continue from the end of another run.
    ///
    /// Errors: [`Error::InvalidParameter`] for a wrong number or value, and for a Foster chain, whose
    /// elements have no temperatures of their own.
    pub fn set_node_temperatures(&mut self, t: &[f64]) -> Result<()> {
        let n = self.node_count();
        if n == 0 || t.len() != n {
            return Err(Error::InvalidParameter(format!(
                "{} node temperatures given for {n} nodes",
                t.len()
            )));
        }
        for &t in t {
            check_t_ambient(t)?;
        }
        if let Model::Network(m) = &mut self.model {
            m.t.copy_from_slice(t);
        }
        Ok(())
    }

    fn check_losses(&self, losses: &[f64]) -> Result<()> {
        if losses.len() != self.source_count() {
            return Err(Error::InvalidParameter(format!(
                "{} losses given for {} heat sources",
                losses.len(),
                self.source_count()
            )));
        }
        if let Some(p) = losses.iter().find(|p| !p.is_finite()) {
            return Err(Error::InvalidParameter(format!("loss {p} W is not finite")));
        }
        Ok(())
    }

    /// Advances the state by `h` in s (finite, `> 0`) with constant losses `losses[k]` in W
    /// (one per heat source, finite) and constant ambient temperature `t_ambient` in °C
    /// during the step. See the module docs for the update formulas.
    ///
    /// A non-finite temperature after the step gives [`Error::NonFinite`].
    pub fn step(&mut self, h: f64, losses: &[f64], t_ambient: f64) -> Result<()> {
        check_h(h)?;
        check_t_ambient(t_ambient)?;
        self.check_losses(losses)?;
        match &mut self.model {
            Model::Foster {
                elements,
                theta,
                t_a,
                cache,
            } => {
                let bits = h.to_bits();
                if cache.as_ref().map(|(b, _)| *b) != Some(bits) {
                    let k = elements
                        .iter()
                        .map(|e| {
                            let x = -h / e.tau;
                            (x.exp(), -x.exp_m1())
                        })
                        .collect();
                    *cache = Some((bits, k));
                }
                let k = &cache.as_ref().expect("cache set above").1;
                for ((th, e), (decay, gain)) in theta.iter_mut().zip(elements.iter()).zip(k) {
                    *th = *th * decay + e.r * losses[0] * gain;
                }
                *t_a = t_ambient;
                if theta.iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite("Foster element temperature".into()));
                }
                Ok(())
            }
            Model::Network(m) => m.step(h, losses, t_ambient),
        }
    }
}

impl NetModel {
    fn reset(&mut self, t_ambient: f64) {
        self.t.iter_mut().for_each(|x| *x = t_ambient);
    }

    /// `s = b·T_a + P` (W) over all nodes, with the constant heat of the network.
    fn source_vector(&self, losses: &[f64], t_ambient: f64) -> Vec<f64> {
        let at_ambient = self.b.iter().map(|b| b * t_ambient);
        let mut s: Vec<f64> = at_ambient.zip(&self.idle).map(|(a, p)| a + p).collect();
        for (&node, &p) in self.sources.iter().zip(losses) {
            s[node] += p;
        }
        s
    }

    fn prepare(&mut self, h: f64) -> Result<()> {
        let bits = h.to_bits();
        if self.cache.as_ref().map(|(b, _)| *b) == Some(bits) {
            return Ok(());
        }
        let d = self.dyn_idx.len();
        let cache = match self.scheme {
            ThermalScheme::Exponential => {
                let (lambda, _) = self.modal.as_ref().ok_or(Error::SingularMatrix)?;
                StepCache::Exp(
                    lambda
                        .iter()
                        .map(|&l| {
                            let x = -l * h;
                            (x.exp(), -x.exp_m1() / l)
                        })
                        .collect(),
                )
            }
            ThermalScheme::Trapezoidal | ThermalScheme::BackwardEuler => {
                let f = if self.scheme == ThermalScheme::Trapezoidal {
                    0.5
                } else {
                    1.0
                };
                let mut a: Vec<f64> = self.gr.iter().map(|g| f * g).collect();
                for i in 0..d {
                    a[i * d + i] += self.c[i] / h;
                }
                StepCache::Implicit(cholesky(&a, d)?)
            }
        };
        self.cache = Some((bits, cache));
        Ok(())
    }

    fn step(&mut self, h: f64, losses: &[f64], t_ambient: f64) -> Result<()> {
        let (d, m) = (self.dyn_idx.len(), self.alg_idx.len());
        let s = self.source_vector(losses, t_ambient);
        let s_m: Vec<f64> = self.alg_idx.iter().map(|&i| s[i]).collect();
        if d > 0 {
            self.prepare(h)?;
            // u = s_d − E·s_m
            let u: Vec<f64> = (0..d)
                .map(|i| {
                    s[self.dyn_idx[i]] - (0..m).map(|k| self.e[i * m + k] * s_m[k]).sum::<f64>()
                })
                .collect();
            let t_d: Vec<f64> = self.dyn_idx.iter().map(|&i| self.t[i]).collect();
            let new_d = match &self.cache.as_ref().expect("prepared above").1 {
                StepCache::Exp(k) => {
                    let (_, q) = self.modal.as_ref().expect("modal data for exponential");
                    let sc: Vec<f64> = self.c.iter().map(|c| c.sqrt()).collect();
                    let y: Vec<f64> = (0..d).map(|i| sc[i] * t_d[i]).collect();
                    let f: Vec<f64> = (0..d).map(|i| u[i] / sc[i]).collect();
                    // z = Qᵀy, g = Qᵀf (eigenvector i is column i of Q)
                    let mut z = vec![0.0; d];
                    for (j, zj) in z.iter_mut().enumerate() {
                        let (mut zy, mut zf) = (0.0, 0.0);
                        for i in 0..d {
                            zy += q[i * d + j] * y[i];
                            zf += q[i * d + j] * f[i];
                        }
                        *zj = zy * k[j].0 + zf * k[j].1;
                    }
                    (0..d)
                        .map(|i| (0..d).map(|j| q[i * d + j] * z[j]).sum::<f64>() / sc[i])
                        .collect::<Vec<f64>>()
                }
                StepCache::Implicit(l) => {
                    let trap = self.scheme == ThermalScheme::Trapezoidal;
                    let mut rhs: Vec<f64> = (0..d)
                        .map(|i| {
                            let mut r = self.c[i] / h * t_d[i] + u[i];
                            if trap {
                                r -= 0.5 * (0..d).map(|j| self.gr[i * d + j] * t_d[j]).sum::<f64>();
                            }
                            r
                        })
                        .collect();
                    cholesky_solve(l, d, &mut rhs);
                    rhs
                }
            };
            for (&i, x) in self.dyn_idx.iter().zip(new_d) {
                self.t[i] = x;
            }
        }
        if m > 0 {
            // T_m = W·(s_m − G_md·T_d)
            let r: Vec<f64> = (0..m)
                .map(|i| {
                    s_m[i]
                        - (0..d)
                            .map(|j| self.g_md[i * d + j] * self.t[self.dyn_idx[j]])
                            .sum::<f64>()
                })
                .collect();
            for i in 0..m {
                self.t[self.alg_idx[i]] = (0..m).map(|k| self.w[i * m + k] * r[k]).sum();
            }
        }
        if self.t.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite("thermal node temperature".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermal::{CauerElement, HeatsinkDevice};

    #[test]
    fn cholesky_solves_spd() {
        // [[4, 2], [2, 3]]·x = [2, 1] → x = [0.5, 0] (hand solution).
        let l = cholesky(&[4.0, 2.0, 2.0, 3.0], 2).unwrap();
        let mut x = vec![2.0, 1.0];
        cholesky_solve(&l, 2, &mut x);
        assert!((x[0] - 0.5).abs() < 1e-15 && x[1].abs() < 1e-15);
        assert_eq!(
            cholesky(&[1.0, 1.0, 1.0, 1.0], 2),
            Err(Error::SingularMatrix)
        );
    }

    #[test]
    fn steady_state_matches_static_network() {
        // Shared heat sink of the steady-state test in network.rs: T_j = [62, 65] °C.
        let dev = |r_jc: f64, r_cs: f64| HeatsinkDevice {
            junction_case: Foster::new(vec![
                FosterElement {
                    r: 0.25 * r_jc,
                    tau: 1e-3,
                },
                FosterElement {
                    r: 0.75 * r_jc,
                    tau: 1e-1,
                },
            ])
            .unwrap(),
            r_case_sink: r_cs,
        };
        let hs = SharedHeatsink {
            devices: vec![dev(0.5, 0.2), dev(0.4, 0.1)],
            r_sink_ambient: 0.5,
        };
        let mut tt =
            ThermalTransient::shared_heatsink(&hs, 100.0, ThermalScheme::default()).unwrap();
        tt.set_steady_state(&[10.0, 20.0], 40.0).unwrap();
        let tj = tt.t_j();
        assert!((tj[0] - 62.0).abs() < 1e-12 && (tj[1] - 65.0).abs() < 1e-12);
        assert!((tt.node_temperatures()[hs.sink_node()] - 55.0).abs() < 1e-12);
        // A step from the steady state keeps it.
        tt.step(0.3, &[10.0, 20.0], 40.0).unwrap();
        assert!((tt.t_j()[1] - 65.0).abs() < 1e-11);
    }

    /// Two chips on their own paths to a cold plate at 60 °C, with a coupling between them and a
    /// constant 5 W source; hand solution of the 2 × 2 system.
    #[test]
    fn fixed_temperature_and_constant_heat() {
        let mut net = ThermalNetwork::new(2);
        net.add_resistance(Some(0), Some(1), 2.0).unwrap();
        net.add_resistance_to_temperature(0, 1.0, 60.0).unwrap();
        net.add_resistance_to_temperature(1, 1.0, 60.0).unwrap();
        net.add_heat_source(1, 5.0).unwrap();
        // Rises over 60 °C: 1.5·a − 0.5·b = 10, 1.5·b − 0.5·a = 20 + 5 → a = 13.75, b = 21.25.
        let want = [73.75, 81.25];
        let t = net.temperatures(&[10.0, 20.0], 25.0).unwrap();
        assert!((t[0] - want[0]).abs() < 1e-12 && (t[1] - want[1]).abs() < 1e-12);
        // Without heat of the devices: a = 5·0.5/2 = 1.25, b = 3.75; ambient does not matter.
        let idle = net.idle_temperatures(-10.0).unwrap();
        assert!((idle[0] - 61.25).abs() < 1e-12 && (idle[1] - 63.75).abs() < 1e-12);
        net.add_capacitance(0, 0.1).unwrap();
        net.add_capacitance(1, 0.2).unwrap();
        for scheme in [ThermalScheme::Exponential, ThermalScheme::BackwardEuler] {
            let mut tt = ThermalTransient::network(&net, &[0, 1], scheme).unwrap();
            tt.set_steady_state(&[10.0, 20.0], 25.0).unwrap();
            assert!((tt.t_j()[0] - want[0]).abs() < 1e-12);
            tt.reset(25.0).unwrap();
            for _ in 0..200 {
                tt.step(0.05, &[10.0, 20.0], 25.0).unwrap();
            }
            assert!((tt.t_j()[1] - want[1]).abs() < 1e-9);
        }
        let r = crate::coupling::solve_network_coupled(
            &net,
            &[0, 1],
            |_| Ok(vec![10.0, 20.0]),
            25.0,
            &crate::coupling::FixedPointOptions::default(),
        )
        .unwrap();
        assert!((r.t_j[0] - want[0]).abs() < 1e-9 && (r.t_j[1] - want[1]).abs() < 1e-9);
        assert!(net.add_resistance_to_temperature(0, 1.0, -300.0).is_err());
        assert!(net.add_heat_source(0, f64::NAN).is_err());
    }

    /// An energy at one instant is the limit of a short pulse.
    #[test]
    fn energy_at_one_instant() {
        let f = Foster::new(vec![
            FosterElement { r: 0.2, tau: 1e-3 },
            FosterElement { r: 0.5, tau: 0.1 },
        ])
        .unwrap();
        let mut a = ThermalTransient::foster(&f).unwrap();
        let mut b =
            ThermalTransient::cauer(&f.to_cauer().unwrap(), ThermalScheme::default()).unwrap();
        for tt in [&mut a, &mut b] {
            tt.reset(40.0).unwrap();
            tt.add_energy(&[0.03]).unwrap();
            // Σ E·R/τ = 0.03·(200 + 5) K.
            assert!((tt.t_j()[0] - 46.15).abs() < 1e-10);
            tt.step(2e-3, &[0.0], 40.0).unwrap();
            let want = 40.0 + 0.03 * (200.0 * (-2.0f64).exp() + 5.0 * (-0.02f64).exp());
            assert!((tt.t_j()[0] - want).abs() < 1e-10);
        }
        let mut net = ThermalNetwork::new(1);
        net.add_resistance(Some(0), None, 1.0).unwrap();
        let mut tt = ThermalTransient::network(&net, &[0], ThermalScheme::default()).unwrap();
        assert!(!tt.stores_energy(0));
        assert!(tt.add_energy(&[1.0]).is_err());
        assert!(tt.add_energy(&[0.0]).is_ok());
    }

    /// Pulses of the power P for D·T on one RC element: T_max − T_a = P·R·(1 − e^(−DT/τ))/(1 − e^(−T/τ))
    /// at the end of the pulse (geometric series), also for τ ≫ T.
    #[test]
    fn periodic_state_of_pulses() {
        let (p, d, t_p) = (80.0, 0.3, 1e-3);
        for tau in [0.4e-3, 5.0, 3000.0] {
            let f = Foster::new(vec![FosterElement { r: 0.5, tau }]).unwrap();
            let one = ThermalTransient::foster(&f).unwrap();
            let two = ThermalTransient::cauer(&f.to_cauer().unwrap(), ThermalScheme::default());
            for mut tt in [one, two.unwrap()] {
                tt.set_steady_state(&[p * d], 30.0).unwrap();
                let run = |tt: &mut ThermalTransient| {
                    tt.step(d * t_p, &[p], 30.0)?;
                    tt.step((1.0 - d) * t_p, &[0.0], 30.0)
                };
                tt.set_periodic_state(t_p, run).unwrap();
                let start = tt.t_j()[0];
                tt.step(d * t_p, &[p], 30.0).unwrap();
                let want = 30.0 + p * 0.5 * (-d * t_p / tau).exp_m1() / (-t_p / tau).exp_m1();
                assert!((tt.t_j()[0] - want).abs() < 1e-7, "{tau}: {}", tt.t_j()[0]);
                tt.step((1.0 - d) * t_p, &[0.0], 30.0).unwrap();
                assert!((tt.t_j()[0] - start).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn invalid_inputs() {
        let f = Foster::new(vec![FosterElement { r: 1.0, tau: 1.0 }]).unwrap();
        let mut tt = ThermalTransient::foster(&f).unwrap();
        assert!(tt.step(0.0, &[1.0], 25.0).is_err());
        assert!(tt.step(f64::NAN, &[1.0], 25.0).is_err());
        assert!(tt.step(1.0, &[1.0, 2.0], 25.0).is_err());
        assert!(tt.step(1.0, &[f64::INFINITY], 25.0).is_err());
        assert!(tt.step(1.0, &[1.0], -300.0).is_err());
        assert!(ThermalTransient::cauer(&Cauer::default(), ThermalScheme::default()).is_err());
        let c = Cauer::new(vec![CauerElement { r: 1.0, c: 1.0 }]).unwrap();
        let mut net = ThermalNetwork::new(2);
        net.add_resistance(Some(0), None, 1.0).unwrap();
        net.add_capacitance(0, 1.0).unwrap();
        assert!(net.add_capacitance(0, 0.0).is_err());
        assert!(net.add_capacitance(2, 1.0).is_err());
        // node 1 is massless and floating
        assert_eq!(
            ThermalTransient::network(&net, &[0], ThermalScheme::BackwardEuler).err(),
            Some(Error::SingularMatrix)
        );
        assert!(ThermalTransient::network(&net, &[5], ThermalScheme::BackwardEuler).is_err());
        assert!(ThermalTransient::cauer(&c, ThermalScheme::Trapezoidal).is_ok());
    }

    #[test]
    fn massless_node_follows_instantly() {
        // Node 0 (C = 1 J/K) –1 K/W– node 1 (massless) –1 K/W– ambient, P at node 0.
        // Hand solution: T_1 = T_a + (T_0 − T_a)/2 at every instant.
        let mut net = ThermalNetwork::new(2);
        net.add_resistance(Some(0), Some(1), 1.0).unwrap();
        net.add_resistance(Some(1), None, 1.0).unwrap();
        net.add_capacitance(0, 1.0).unwrap();
        for scheme in [
            ThermalScheme::Exponential,
            ThermalScheme::Trapezoidal,
            ThermalScheme::BackwardEuler,
        ] {
            let mut tt = ThermalTransient::network(&net, &[0], scheme).unwrap();
            tt.reset(20.0).unwrap();
            tt.step(0.1, &[5.0], 20.0).unwrap();
            let t = tt.node_temperatures();
            assert!((t[1] - (20.0 + (t[0] - 20.0) / 2.0)).abs() < 1e-13);
            // Exact for the exponential scheme: R = 2 K/W, τ = 2 s,
            // T_0 = 20 + 10·(1 − e^{−0.05}).
            if scheme == ThermalScheme::Exponential {
                let want = 20.0 + 10.0 * (1.0 - (-0.05f64).exp());
                assert!((t[0] - want).abs() < 1e-13);
            }
        }
    }
}
