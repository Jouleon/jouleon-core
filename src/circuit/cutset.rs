//! Cut sets of inductors, windings and current sources (documentation of [`super::switching`],
//! "Inductor cut sets").

use std::collections::BTreeMap;

use super::transformer::{find, union};
use super::{Circuit, ElementKind, NodeId, Waveform};

/// A cut law Σ s_j·i_j + Σ s_j·I_j(t) = 0 between the currents i_j of inductors and windings and the
/// values I_j of current sources: Kirchhoff's current law of a part of the circuit that only they
/// connect to the rest.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CutLaw {
    /// (inductor or winding, s_j), s_j = 1 if its current leaves the part, −1 if it enters.
    pub terms: Vec<(usize, f64)>,
    /// (current source, s_j).
    pub sources: Vec<(usize, f64)>,
}

/// True for inductors and transformer windings.
pub(super) fn is_inductive(k: &ElementKind) -> bool {
    k.is_inductor()
        || matches!(
            k,
            ElementKind::Transformer { .. } | ElementKind::Winding { .. }
        )
}

/// The cut laws of `c`, one for each part that inductive elements and current sources alone connect to
/// the rest; `refs` are the nodes with a reference to ground of their own. A switch or diode
/// connects its nodes in every state, because its off-state resistance is finite.
///
/// A part that a VCCS leaves has no law here: its current follows from the voltages.
pub(super) fn find_cut_laws(c: &Circuit, refs: &[NodeId]) -> Vec<CutLaw> {
    let mut comp: Vec<usize> = (0..=c.node_count()).collect();
    for e in &c.elements {
        let conducts = !is_inductive(&e.kind)
            && !matches!(
                e.kind,
                ElementKind::CurrentSource(_) | ElementKind::Vccs { .. }
            );
        if conducts {
            union(&mut comp, e.a.0, e.b.0);
        }
    }
    for r in refs {
        union(&mut comp, 0, r.0);
    }
    let mut laws: BTreeMap<usize, CutLaw> = BTreeMap::new();
    let mut unknown = vec![find(&mut comp, 0)];
    for (j, e) in c.elements.iter().enumerate() {
        let (a, b) = (find(&mut comp, e.a.0), find(&mut comp, e.b.0));
        if a == b {
            continue;
        }
        for (part, s) in [(a, 1.0), (b, -1.0)] {
            let law = laws.entry(part).or_insert(CutLaw {
                terms: Vec::new(),
                sources: Vec::new(),
            });
            match e.kind {
                ElementKind::CurrentSource(_) => law.sources.push((j, s)),
                ElementKind::Vccs { .. } => unknown.push(part),
                _ => law.terms.push((j, s)),
            }
        }
    }
    laws.retain(|part, l| !unknown.contains(part) && !l.terms.is_empty());
    laws.into_values().collect()
}

/// For each of `laws` an element whose current the law gives, from those that `usable` admits, so that
/// the laws determine all of them together (Gaussian elimination): (law, element). A law that follows
/// from the others, or has no usable element, is left out.
pub(super) fn dependent_currents(
    laws: &[&CutLaw],
    usable: impl Fn(usize) -> bool,
) -> Vec<(usize, usize)> {
    // Reduced rows with their pivot; the coefficients stay −1, 0, 1 up to rounding.
    const ZERO: f64 = 1e-9;
    let mut rows: Vec<(usize, BTreeMap<usize, f64>)> = Vec::new();
    let mut out = Vec::new();
    for (q, l) in laws.iter().enumerate() {
        let mut row: BTreeMap<usize, f64> =
            l.terms.iter().copied().filter(|t| usable(t.0)).collect();
        for (p, prow) in &rows {
            if let Some(f) = row.get(p).map(|v| v / prow[p]) {
                for (j, v) in prow {
                    *row.entry(*j).or_insert(0.0) -= f * v;
                }
                row.retain(|_, v| v.abs() > ZERO);
            }
        }
        if let Some(&p) = row.keys().next() {
            out.push((q, p));
            rows.push((p, row));
        }
    }
    out
}

/// The laws of the parts that only inductive elements, constant current sources and switched elements
/// in the off state connect to the rest while the switched elements are in the states `on`, each with
/// the conductance (S) of the off-state elements that leave the part. `refs` as in [`find_cut_laws`].
pub(super) fn find_off_state_laws(c: &Circuit, refs: &[NodeId], on: &[bool]) -> Vec<(CutLaw, f64)> {
    let mut comp: Vec<usize> = (0..=c.node_count()).collect();
    let off = |j: usize| c.elements[j].is_switched() && !on[j];
    for (j, e) in c.elements.iter().enumerate() {
        let source = matches!(
            e.kind,
            ElementKind::CurrentSource(_) | ElementKind::Vccs { .. }
        );
        if !(is_inductive(&e.kind) || source || off(j)) {
            union(&mut comp, e.a.0, e.b.0);
        }
    }
    for r in refs {
        union(&mut comp, 0, r.0);
    }
    let mut laws: BTreeMap<usize, (CutLaw, f64)> = BTreeMap::new();
    let mut unknown = vec![find(&mut comp, 0)];
    for (j, e) in c.elements.iter().enumerate() {
        let (a, b) = (find(&mut comp, e.a.0), find(&mut comp, e.b.0));
        if a == b {
            continue;
        }
        for (part, s) in [(a, 1.0), (b, -1.0)] {
            let empty = || CutLaw {
                terms: Vec::new(),
                sources: Vec::new(),
            };
            let (law, g) = laws.entry(part).or_insert_with(|| (empty(), 0.0));
            match e.kind {
                ElementKind::CurrentSource(Waveform::Dc { .. }) => law.sources.push((j, s)),
                ElementKind::Switch { r_off, .. }
                | ElementKind::Diode { r_off, .. }
                | ElementKind::Igbt { r_off, .. }
                | ElementKind::Thyristor { r_off, .. } => *g += 1.0 / r_off,
                _ if is_inductive(&e.kind) => law.terms.push((j, s)),
                _ => unknown.push(part),
            }
        }
    }
    laws.retain(|part, _| !unknown.contains(part));
    laws.into_values().collect()
}
