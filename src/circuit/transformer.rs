//! Multi-winding transformer: model, MNA stamp, isolated windings and losses.
//!
//! **Elements.** A transformer with W windings (2 ≤ W ≤ [`MAX_WINDINGS`]) is W circuit
//! elements: winding 1 is the [`ElementKind::Transformer`] element (it carries the
//! magnetizing inductance L_m and the optional [`TransformerCore`]), windings 2 … W are
//! [`ElementKind::Winding`] elements that name it and come after it in element order
//! ([`Circuit::transformer`] builds them). A centre-tapped winding is two windings that share
//! the tap node. Each winding has its own branch current i_k, from its dotted terminal `a`
//! through the winding to `b` (into the dot).
//!
//! **Model** (coupled-inductor T model with ideal magnetizing coupling and explicit leakage;
//! Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. "Basic Magnetics
//! Theory", transformer model with magnetizing and leakage inductances): with the turns ratios
//! n_k = N_k/N_1 and the magnetizing current referred to winding 1
//! (ampere-turn balance N_1·i_m = Σ_j N_j·i_j)
//!
//! ```text
//! i_m = Σ_j n_j·i_j
//! v_k = R_k·i_k + L_σk·di_k/dt + n_k·L_m·di_m/dt
//!     = R_k·i_k + Σ_j L_kj·di_j/dt,      L_kj = L_m·n_k·n_j + δ_kj·L_σk
//! ```
//!
//! The inductance matrix L = L_m·n·nᵀ + diag(L_σ) is symmetric and, with every L_σk > 0,
//! positive definite, so the winding currents are independent states (like inductor
//! currents): they are continuous at switching events, they are the states of the
//! periodic steady state, and the stored energy is ½·iᵀ·L·i = ½·Σ L_σk·i_k² + ½·L_m·i_m².
//! An ideal transformer (L_σ → 0, L_m → ∞) is approached with a small leakage; L_σ = 0 is
//! rejected because the winding currents would then no longer be independent states.
//!
//! **MNA stamp.** Branch row k of a transient step with companion coefficient α(L) and history
//! β(L) of the inductor (`stamp::alpha`, `stamp::beta`: backward Euler,
//! trapezoidal or BDF2, the same rule as every other reactive element of the step):
//!
//! ```text
//! v_a,k − v_b,k − R_k·i_k − Σ_j α(L_kj)·i_j = −β_k
//! β_k = Σ_j β(L_kj; x_j, x_j,prev) + [trapezoidal] y_k,    y_k = v_k − R_k·i_k
//! ```
//!
//! (the companion models are linear in the inductance, so the coupled form is the sum of the
//! single-inductor forms; Vlach & Singhal, *Computer Methods for Circuit Analysis and Design*,
//! 2nd ed., ch. 13). DC: v_k = R_k·i_k (a winding is its resistance; no coupling at DC). Initial
//! condition and consistent solves: the winding is a current source i_k = state, like an
//! inductor.
//!
//! **Isolated windings.** A winding circuit without a galvanic path to ground (an isolated
//! secondary) has no defined potential and would make the MNA matrix singular. Every
//! galvanically connected part of the circuit that is magnetically linked (through
//! transformer windings, possibly over several transformers) to the part that contains
//! ground, but is not galvanically connected to ground itself, is referenced at its lowest
//! node through a conductance of 1 S to ground. By KCL over that isolated part, the current
//! through the reference is exactly zero, so the reference does not change any current or
//! voltage difference; it fixes the potential of that node to 0 V (SPICE needs a resistor to
//! ground there). A part that is linked neither galvanically nor magnetically to ground keeps
//! its [`crate::Error::SingularMatrix`].
//!
//! **Losses** ([`transformer_losses`]): copper loss R_k·I_k,rms² per winding (DC winding
//! resistance; no skin or proximity effect) and, when [`TransformerCore`] is given, the iGSE
//! core loss ([`SteinmetzParams::core_loss_piecewise_linear`], Venkatachalam 2002) of the
//! magnetizing flux density B(t) = L_m·i_m(t)/(N_1·A_e) (flux linkage λ_1 = N_1·A_e·B =
//! L_m·i_m of the magnetizing inductance, as for an inductor in
//! [`crate::losses::InductorParams::losses_from_current_waveform`]). The core loss is a
//! post-processed estimate: the circuit's magnetizing inductance is lossless, so the core
//! loss is not part of [`super::losses::PowerBalance`]; the copper loss is (in
//! `p_dissipated`), and the magnetic energy is in `p_stored`.

use serde::{Deserialize, Serialize};

use super::stamp::{alpha, beta, History, MnaSystem, StepMethod};
use super::{Circuit, ElementKind, NodeId, SwitchingResult};
use crate::losses::SteinmetzParams;
use crate::{Error, Result};

/// Largest number of windings of one transformer.
pub const MAX_WINDINGS: usize = 4;

/// Conductance (S) of the reference of an isolated winding circuit to ground; it carries no
/// current (module docs), so its value only affects the conditioning.
pub(crate) const G_REF: f64 = 1.0;

/// One winding for [`Circuit::transformer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransformerWinding {
    /// Dotted terminal.
    pub a: NodeId,
    /// Undotted terminal (different from `a`).
    pub b: NodeId,
    /// Turns N_k (finite, > 0).
    pub turns: f64,
    /// Winding resistance R_k in Ω (finite, ≥ 0).
    pub r: f64,
    /// Leakage inductance L_σk in H (finite, > 0).
    pub l_leak: f64,
    /// Winding current (A, a → b) at t = 0 for [`super::InitialCondition::Elements`] and
    /// as the default start state of [`Circuit::switching_transient`].
    pub i0: f64,
}

impl TransformerWinding {
    /// Winding from `a` (dot) to `b` with `turns` N (> 0), resistance `r` (Ω), leakage
    /// `l_leak` (H) and initial current 0 A.
    pub fn new(a: NodeId, b: NodeId, turns: f64, r: f64, l_leak: f64) -> Self {
        Self {
            a,
            b,
            turns,
            r,
            l_leak,
            i0: 0.0,
        }
    }
}

/// Core data of a transformer for the core loss of [`transformer_losses`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerCore {
    /// Steinmetz parameters of the core material (iGSE).
    pub steinmetz: SteinmetzParams,
    /// Effective core cross-section A_e in m² (finite, > 0).
    pub a_e: f64,
    /// Effective core volume V_e in m³ (finite, ≥ 0).
    pub v_e: f64,
}

impl TransformerCore {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`] naming the
    /// transformer element `name`).
    pub fn validate(&self, name: &str) -> Result<()> {
        self.steinmetz
            .validate()
            .map_err(|e| Error::InvalidParameter(format!("{name}.core: {e}")))?;
        if !(self.a_e.is_finite() && self.a_e > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "{name}.core.a_e must be finite and > 0 m²"
            )));
        }
        if !(self.v_e.is_finite() && self.v_e >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "{name}.core.v_e must be finite and >= 0 m³"
            )));
        }
        Ok(())
    }
}

/// Checks the transformer groups of `c` (per-element parameters are checked before): every
/// [`ElementKind::Winding`] names an earlier [`ElementKind::Transformer`] element, and every
/// transformer has 2 to [`MAX_WINDINGS`] windings.
pub(crate) fn validate_groups(c: &Circuit) -> Result<()> {
    let mut count = vec![0usize; c.elements.len()];
    for (k, e) in c.elements.iter().enumerate() {
        match &e.kind {
            ElementKind::Transformer { .. } => count[k] += 1,
            ElementKind::Winding { transformer, .. } => {
                let t = c.elements[..k].iter().position(|o| {
                    &o.name == transformer && matches!(o.kind, ElementKind::Transformer { .. })
                });
                match t {
                    Some(t) => count[t] += 1,
                    None => {
                        return Err(Error::InvalidParameter(format!(
                            "{}.transformer: \"{transformer}\" must be a transformer element \
                             that comes before this winding",
                            e.name
                        )))
                    }
                }
            }
            _ => {}
        }
    }
    for (k, e) in c.elements.iter().enumerate() {
        if matches!(e.kind, ElementKind::Transformer { .. })
            && !(2..=MAX_WINDINGS).contains(&count[k])
        {
            return Err(Error::InvalidParameter(format!(
                "{}: a transformer needs 2 to {MAX_WINDINGS} windings, it has {}",
                e.name, count[k]
            )));
        }
    }
    Ok(())
}

/// One transformer of a validated circuit.
#[derive(Debug, Clone)]
pub(crate) struct Group {
    /// Element indices of the windings: the transformer element first, then its windings in
    /// element order.
    pub elements: Vec<usize>,
    /// Turns ratios n_k = N_k/N_1 (dimensionless), n_1 = 1.
    pub n: Vec<f64>,
    /// Leakage inductance L_σk per winding in H.
    pub l_leak: Vec<f64>,
    /// Winding resistance R_k per winding in Ω.
    pub r: Vec<f64>,
    /// Magnetizing inductance L_m in H (referred to winding 1).
    pub l_m: f64,
    /// Turns N_1.
    pub turns_1: f64,
    /// Core data of the transformer element.
    pub core: Option<TransformerCore>,
}

impl Group {
    /// Inductance matrix entry L_kj = L_m·n_k·n_j + δ_kj·L_σk in H.
    pub fn l(&self, k: usize, j: usize) -> f64 {
        let m = self.l_m * self.n[k] * self.n[j];
        if k == j {
            m + self.l_leak[k]
        } else {
            m
        }
    }

    /// Magnetizing current i_m = Σ n_k·i_k (A) for winding currents `i` (A).
    pub fn i_m(&self, i: &[f64]) -> f64 {
        self.n.iter().zip(i).map(|(n, i)| n * i).sum()
    }

    /// Stored magnetic energy ½·iᵀ·L·i = ½·Σ L_σk·i_k² + ½·L_m·i_m² in J.
    pub fn energy(&self, i: &[f64]) -> f64 {
        let leak: f64 = self.l_leak.iter().zip(i).map(|(l, i)| l * i * i).sum();
        0.5 * (leak + self.l_m * self.i_m(i).powi(2))
    }

    /// di/dt = L⁻¹·y (A/s) for inductive winding voltages `y` (V), by the Sherman–Morrison
    /// formula for L = D + L_m·n·nᵀ, D = diag(L_σ):
    /// L⁻¹·y = D⁻¹·y − D⁻¹·n·(L_m·nᵀ·D⁻¹·y)/(1 + L_m·nᵀ·D⁻¹·n)
    /// (Golub & Van Loan, *Matrix Computations*, 4th ed., §2.1.4).
    pub fn didt(&self, y: &[f64]) -> Vec<f64> {
        let dy: Vec<f64> = y.iter().zip(&self.l_leak).map(|(y, l)| y / l).collect();
        let dn: Vec<f64> = self
            .n
            .iter()
            .zip(&self.l_leak)
            .map(|(n, l)| n / l)
            .collect();
        let num: f64 = self.n.iter().zip(&dy).map(|(n, d)| n * d).sum::<f64>() * self.l_m;
        let den = 1.0 + self.l_m * self.n.iter().zip(&dn).map(|(n, d)| n * d).sum::<f64>();
        dy.iter().zip(&dn).map(|(a, b)| a - b * num / den).collect()
    }
}

/// The transformers of a validated circuit and the references of its isolated winding
/// circuits (module docs).
#[derive(Debug, Clone, Default)]
pub(crate) struct Magnetics {
    pub groups: Vec<Group>,
    /// Per element: (group, winding index) of a transformer winding.
    pub winding_of: Vec<Option<(usize, usize)>>,
    /// Nodes referenced to ground through [`G_REF`].
    pub refs: Vec<NodeId>,
}

pub(super) fn find(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i];
    }
    i
}

pub(super) fn union(p: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(p, a), find(p, b));
    if ra != rb {
        p[ra.max(rb)] = ra.min(rb);
    }
}

impl Magnetics {
    /// Groups and references of the validated circuit `c`; `extra_edges` are further galvanic
    /// connections between nodes (ports of coupled devices).
    pub fn new(c: &Circuit, extra_edges: &[(NodeId, NodeId)]) -> Self {
        let mut winding_of = vec![None; c.elements.len()];
        let mut groups: Vec<Group> = Vec::new();
        for (k, e) in c.elements.iter().enumerate() {
            match &e.kind {
                ElementKind::Transformer {
                    turns,
                    l_m,
                    r,
                    l_leak,
                    core,
                    ..
                } => {
                    winding_of[k] = Some((groups.len(), 0));
                    groups.push(Group {
                        elements: vec![k],
                        n: vec![1.0],
                        l_leak: vec![*l_leak],
                        r: vec![*r],
                        l_m: *l_m,
                        turns_1: *turns,
                        core: core.clone(),
                    });
                }
                ElementKind::Winding {
                    transformer,
                    turns,
                    r,
                    l_leak,
                    ..
                } => {
                    let g = groups
                        .iter()
                        .position(|g| &c.elements[g.elements[0]].name == transformer);
                    if let Some(g) = g {
                        let grp = &mut groups[g];
                        winding_of[k] = Some((g, grp.elements.len()));
                        grp.elements.push(k);
                        grp.n.push(turns / grp.turns_1);
                        grp.l_leak.push(*l_leak);
                        grp.r.push(*r);
                    }
                }
                _ => {}
            }
        }
        let refs = if groups.is_empty() {
            Vec::new()
        } else {
            isolated_refs(c, &groups, extra_edges)
        };
        Self {
            groups,
            winding_of,
            refs,
        }
    }

    /// Reference conductances of the isolated winding circuits (every DC-type and transient
    /// system).
    pub fn stamp_refs(&self, sys: &mut MnaSystem) {
        for n in &self.refs {
            let r = n.0 - 1;
            sys.a.add(r, r, G_REF);
        }
    }

    /// Matrix part of the transient stamp: −α(L_kj) in branch row k, column j, for step `h`
    /// (s) and `method`; `map` gives the branch of every element. Includes
    /// [`Self::stamp_refs`].
    pub fn stamp_matrix(
        &self,
        sys: &mut MnaSystem,
        map: &[Option<usize>],
        h: f64,
        method: StepMethod,
    ) {
        self.stamp_matrix_rows(sys, map, h, |_| method);
    }

    /// [`Self::stamp_matrix`] with the integration rule chosen per branch row:
    /// `method_of(element)` for the row of winding `element`. Each row is the discretisation
    /// of its own winding equation v_k = R_k·i_k + Σ_j L_kj·di_j/dt, so the rows may use
    /// different rules (the switching engine damps stiff off-state windings with backward
    /// Euler, `switching` module docs).
    pub fn stamp_matrix_rows(
        &self,
        sys: &mut MnaSystem,
        map: &[Option<usize>],
        h: f64,
        method_of: impl Fn(usize) -> StepMethod,
    ) {
        self.stamp_refs(sys);
        for g in &self.groups {
            for (k, &ek) in g.elements.iter().enumerate() {
                let Some(bk) = map[ek] else { continue };
                let method = method_of(ek);
                let row = sys.branch_row(bk);
                for (j, &ej) in g.elements.iter().enumerate() {
                    let Some(bj) = map[ej] else { continue };
                    let col = sys.branch_row(bj);
                    sys.a.add(row, col, -alpha(method, g.l(k, j), h));
                }
            }
        }
    }

    /// Right-hand side of the transient stamp: −β_k in branch row k (module docs), from the
    /// histories `hist(element)` of the windings (x = i_k in A, y = v_k − R_k·i_k in V).
    pub fn stamp_rhs<'h>(
        &self,
        sys: &mut MnaSystem,
        map: &[Option<usize>],
        h: f64,
        method: StepMethod,
        hist: impl Fn(usize) -> &'h History,
    ) {
        self.stamp_rhs_rows(sys, map, h, |_| method, hist);
    }

    /// [`Self::stamp_rhs`] with the integration rule `method_of(element)` per branch row (see
    /// [`Self::stamp_matrix_rows`]).
    pub fn stamp_rhs_rows<'h>(
        &self,
        sys: &mut MnaSystem,
        map: &[Option<usize>],
        h: f64,
        method_of: impl Fn(usize) -> StepMethod,
        hist: impl Fn(usize) -> &'h History,
    ) {
        for g in &self.groups {
            for (k, &ek) in g.elements.iter().enumerate() {
                let Some(bk) = map[ek] else { continue };
                let method = method_of(ek);
                let mut b = match method {
                    StepMethod::Trapezoidal => hist(ek).y,
                    _ => 0.0,
                };
                for (j, &ej) in g.elements.iter().enumerate() {
                    let s = History {
                        y: 0.0,
                        ..*hist(ej)
                    };
                    b += beta(method, g.l(k, j), h, &s);
                }
                let row = sys.branch_row(bk);
                sys.b[row] -= b;
            }
        }
    }

    /// di_k/dt (A/s) of the winding `element` from the inductive voltages `y(element)`
    /// (V) of all windings of its transformer; `None` for other elements.
    pub fn didt(&self, element: usize, y: impl Fn(usize) -> f64) -> Option<f64> {
        let (g, k) = self.winding_of.get(element).copied().flatten()?;
        let grp = &self.groups[g];
        let ys: Vec<f64> = grp.elements.iter().map(|&e| y(e)).collect();
        Some(grp.didt(&ys)[k])
    }
}

/// Reference nodes of the isolated winding circuits (module docs).
fn isolated_refs(c: &Circuit, groups: &[Group], extra: &[(NodeId, NodeId)]) -> Vec<NodeId> {
    let n = c.node_count() + 1;
    let mut galv: Vec<usize> = (0..n).collect();
    for e in &c.elements {
        union(&mut galv, e.a.0, e.b.0);
    }
    for (a, b) in extra {
        if a.0 < n && b.0 < n {
            union(&mut galv, a.0, b.0);
        }
    }
    // Magnetic links between the galvanic parts of the windings of one transformer.
    let mut mag = galv.clone();
    for g in groups {
        let parts: Vec<usize> = g
            .elements
            .iter()
            .map(|&e| find(&mut galv, c.elements[e].a.0))
            .collect();
        for w in parts.windows(2) {
            union(&mut mag, w[0], w[1]);
        }
    }
    let ground = find(&mut galv, 0);
    let ground_cluster = find(&mut mag, ground);
    let mut refs = Vec::new();
    let mut done = vec![false; n];
    for node in 1..n {
        let part = find(&mut galv, node);
        if part == ground || done[part] {
            continue;
        }
        done[part] = true;
        if find(&mut mag, part) == ground_cluster {
            // `node` is the lowest node of its part (nodes are visited in order).
            refs.push(NodeId(node));
        }
    }
    refs
}

/// Copper loss of one winding over the window of [`transformer_losses`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerWindingLoss {
    /// Element name of the winding.
    pub element: String,
    /// RMS winding current I_rms = √((1/T)·∫i² dt) in A.
    pub i_rms: f64,
    /// Copper loss R·I_rms² in W.
    pub p_copper: f64,
}

/// Losses of one transformer over a window, averages in W.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransformerLosses {
    /// Name of the transformer element (winding 1).
    pub name: String,
    /// Copper loss per winding, winding 1 first.
    pub windings: Vec<TransformerWindingLoss>,
    /// Total copper loss Σ R_k·I_k,rms² in W.
    pub p_copper: f64,
    /// RMS magnetizing current referred to winding 1, in A.
    pub i_m_rms: f64,
    /// iGSE core loss in W of the magnetizing flux; `None` without [`TransformerCore`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_core: Option<f64>,
    /// Peak AC flux density B̂ = (B_max − B_min)/2 in T over the window; `None` without
    /// [`TransformerCore`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_peak: Option<f64>,
}

impl TransformerLosses {
    /// Copper plus core loss in W (core 0 without core data).
    pub fn total(&self) -> f64 {
        self.p_copper + self.p_core.unwrap_or(0.0)
    }
}

/// Losses (W) of every transformer of `c` over the window `(t_a, t_b)` (s) of a switching
/// transient `res` of `c`, in element order of the transformer elements (module docs). Use
/// one period in periodic steady state: the core loss treats the window as one period of a
/// periodic flux (the iGSE of [`SteinmetzParams::core_loss_piecewise_linear`] on the
/// accepted time points, exact for the piecewise-linear current between them; in a run with
/// SDIRK4 steps on [`CORE_LOSS_SUBSAMPLES`] sub-intervals per step from the local cubic; a
/// flux that does not return to its start value is closed by a linear segment, in a run with
/// SDIRK4 steps by removing the drift as a linear ramp over the window instead, because the
/// closing segment would span only one sub-interval). `b_peak` keeps the drift.
///
/// Errors: [`Error::InvalidParameter`] for a window outside the recorded range, a result of
/// another circuit, or invalid core data; [`Error::NonFinite`] on overflow.
pub fn transformer_losses(
    c: &Circuit,
    res: &SwitchingResult,
    window: (f64, f64),
) -> Result<Vec<TransformerLosses>> {
    c.validate()?;
    let (t_a, t_b) = window;
    let (first, last) = match (res.times.first(), res.times.last()) {
        (Some(f), Some(l)) => (*f, *l),
        _ => return Err(Error::InvalidParameter("empty switching result".into())),
    };
    if !(t_a.is_finite() && t_b.is_finite() && first <= t_a && t_a < t_b && t_b <= last) {
        return Err(Error::InvalidParameter(format!(
            "window [{t_a}, {t_b}] s must lie in the recorded range [{first}, {last}] s"
        )));
    }
    if res.element_currents.len() != c.elements.len() {
        return Err(Error::InvalidParameter(
            "switching result does not belong to this circuit".into(),
        ));
    }
    let period = t_b - t_a;
    let mag = Magnetics::new(c, &[]);
    let mut out = Vec::with_capacity(mag.groups.len());
    for g in &mag.groups {
        let mut windings = Vec::with_capacity(g.elements.len());
        let mut p_copper = 0.0;
        for (k, &e) in g.elements.iter().enumerate() {
            let i = &res.element_currents[e];
            let i2 = res.integrate(i, Some(i), t_a, t_b) / period;
            let p = g.r[k] * i2;
            p_copper += p;
            windings.push(TransformerWindingLoss {
                element: c.elements[e].name.clone(),
                i_rms: i2.max(0.0).sqrt(),
                p_copper: p,
            });
        }
        // Magnetizing current on the time points (right limits at repeated times), with the
        // window ends interpolated.
        let i_m: Vec<f64> = (0..res.times.len())
            .map(|p| {
                g.elements
                    .iter()
                    .zip(&g.n)
                    .map(|(&e, n)| n * res.element_currents[e][p])
                    .sum()
            })
            .collect();
        let i_m_rms = (res.integrate(&i_m, Some(&i_m), t_a, t_b) / period)
            .max(0.0)
            .sqrt();
        let (p_core, b_peak) = match &g.core {
            None => (None, None),
            Some(core) => {
                let (t, im) = window_points(res, &i_m, t_a, t_b);
                let scale = g.l_m / (g.turns_1 * core.a_e);
                let b: Vec<f64> = im.iter().map(|i| scale * i).collect();
                let n = t.len() - 1; // drop the closing point at t_b
                let p = if res.cubic_between_points() {
                    // Sub-sampled flux: a drift b(t_b) − b(t_a) closed over the last
                    // sub-interval would weigh |ΔB/Δt|^α·Δt by CORE_LOSS_SUBSAMPLES^(α−1)
                    // more than over the last step; remove it as a linear ramp instead.
                    let d = (b[n] - b[0]) / period;
                    let b_closed: Vec<f64> = t
                        .iter()
                        .zip(&b)
                        .map(|(tk, bk)| bk - d * (tk - t_a))
                        .collect();
                    core.steinmetz
                        .core_loss_piecewise_linear(period, &t[..n], &b_closed[..n], core.v_e)?
                        .p
                } else {
                    core.steinmetz
                        .core_loss_piecewise_linear(period, &t[..n], &b[..n], core.v_e)?
                        .p
                };
                let b_max = b.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let b_min = b.iter().copied().fold(f64::INFINITY, f64::min);
                (Some(p), Some(0.5 * (b_max - b_min)))
            }
        };
        let tl = TransformerLosses {
            name: c.elements[g.elements[0]].name.clone(),
            windings,
            p_copper,
            i_m_rms,
            p_core,
            b_peak,
        };
        let finite = tl.p_copper.is_finite()
            && tl.i_m_rms.is_finite()
            && tl.p_core.is_none_or(f64::is_finite)
            && tl.b_peak.is_none_or(f64::is_finite);
        if !finite {
            return Err(Error::NonFinite(format!(
                "losses of transformer {}",
                tl.name
            )));
        }
        out.push(tl);
    }
    Ok(out)
}

/// Sub-intervals per accepted step for the core-loss flux of a run with SDIRK4 steps
/// ([`SwitchingResult::steps_sdirk`] > 0 with smooth sources; count): the flux between two
/// accepted points is sampled from the local cubic of [`SwitchingResult::interpolate`] at this
/// many equal sub-intervals. Reason: SDIRK4 takes long steps (10 to 140 per period of a sine
/// at rel_tol 1e-3 to 1e-8), and the piecewise-linear iGSE and the peak flux on the accepted
/// points alone lose about (ωh)²/8 of B̂ (chord of a sine of angular frequency ω over a step
/// h). With M sub-intervals the chord error is (ωh/M)²/8. Measured in
/// `tests/circuit_transformer.rs`, `sine_driven_core_loss_matches_closed_form` (error of P
/// against the closed form, in units of rel_tol, rel_tol 1e-3 … 1e-8): M = 32 gives 4.3, 3.5,
/// 3.0, 7.9, 8.1, 22 (the cubic dominates down to 1e-6; at 1e-7 the chords are about half of
/// the error, at 1e-8 most of it); M = 8 gave 5.2,
/// 5.2, 7.3, 22, 40, 173; M = 1 gave 26, 97, 335, 1257, 3549, 10750; the trapezoidal steps
/// before #262 gave 17, 28, 159, 232, 644, 3696. Cost: M interpolations per step in the window.
pub const CORE_LOSS_SUBSAMPLES: usize = 32;

/// The distinct time points of `res` in [t_a, t_b] (s) with the values of `y`: the window
/// ends interpolated ([`SwitchingResult::value_at`]), the right limit at a repeated time. In a
/// run with SDIRK4 steps the window ends come from the local cubic and every step is split
/// into [`CORE_LOSS_SUBSAMPLES`] sub-intervals with values from the cubic.
fn window_points(res: &SwitchingResult, y: &[f64], t_a: f64, t_b: f64) -> (Vec<f64>, Vec<f64>) {
    let mut t = vec![t_a];
    let mut v = vec![res.value_for_balance(y, t_a)];
    for (k, &tk) in res.times.iter().enumerate() {
        if tk <= t_a || tk >= t_b {
            continue;
        }
        if t.last() == Some(&tk) {
            if let Some(l) = v.last_mut() {
                *l = y[k];
            }
        } else {
            t.push(tk);
            v.push(y[k]);
        }
    }
    // Value at t_b: the left limit of the last point at t_b (the end of the period).
    let k_end = res.times.partition_point(|&s| s < t_b);
    let v_end = if k_end < res.times.len() && res.times[k_end] == t_b {
        y[k_end]
    } else {
        res.value_for_balance(y, t_b)
    };
    t.push(t_b);
    v.push(v_end);
    if !res.cubic_between_points() {
        return (t, v);
    }
    // Sub-sample every interval between two points from the cubic (inside the interval: the
    // cubic of the segment that contains it; the points keep their recorded values).
    let m = CORE_LOSS_SUBSAMPLES;
    let mut ts = Vec::with_capacity((t.len() - 1) * m + 1);
    let mut vs = Vec::with_capacity((t.len() - 1) * m + 1);
    for (w, &vw) in t.windows(2).zip(&v) {
        ts.push(w[0]);
        vs.push(vw);
        for j in 1..m {
            let s = w[0] + (w[1] - w[0]) * j as f64 / m as f64;
            // A sub-sample of a very short step can round onto its neighbour: skip it.
            if s > ts[ts.len() - 1] && s < w[1] {
                ts.push(s);
                vs.push(res.interpolate(y, s));
            }
        }
    }
    ts.push(t_b);
    vs.push(v_end);
    (ts, vs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group() -> Group {
        Group {
            elements: vec![0, 1, 2],
            n: vec![1.0, 0.5, 2.0],
            l_leak: vec![1e-6, 2e-6, 3e-6],
            r: vec![0.0; 3],
            l_m: 1e-3,
            turns_1: 10.0,
            core: None,
        }
    }

    #[test]
    fn didt_inverts_the_inductance_matrix() {
        // L·(L⁻¹·y) = y for the dense 3×3 matrix L_kj = L_m·n_k·n_j + δ_kj·L_σk.
        let g = group();
        let y = [1.0, -2.0, 0.5];
        let d = g.didt(&y);
        for (k, yk) in y.iter().enumerate() {
            let back: f64 = (0..3).map(|j| g.l(k, j) * d[j]).sum();
            assert!((back - yk).abs() < 1e-9 * yk.abs().max(1.0), "{k}: {back}");
        }
    }

    #[test]
    fn energy_is_the_quadratic_form() {
        let g = group();
        let i = [3.0, -1.0, 0.25];
        let q: f64 = (0..3)
            .flat_map(|k| (0..3).map(move |j| (k, j)))
            .map(|(k, j)| g.l(k, j) * i[k] * i[j])
            .sum();
        assert!((g.energy(&i) - 0.5 * q).abs() < 1e-15);
    }
}
