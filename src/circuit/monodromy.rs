//! Monodromy matrix M = ∂x(T)/∂x₀ of a switched circuit from the state matrices of its segments, and
//! the periodic steady state for a switching sequence.
//!
//! Between two switching events the circuit is linear, dx/dt = A·x + b(t), so a change of the
//! start state goes through a segment of the length Δt with e^(A·Δt), and over the period
//!
//! ```text
//! M = e^(A_n·Δt_n) · … · e^(A_1·Δt_1)
//! ```
//!
//! At a gate edge the instant does not depend on x. At the turn-on and turn-off of a diode it does,
//! but both circuits give the same dx/dt there (v = V_F0 and i = 0 satisfy both), so that the
//! correction for the moved instant is zero (T. J. Aprille, T. N. Trick, Proc. IEEE 60(1), 1972; for
//! the correction D. Giaouris et al., "Stability analysis of the continuous-conduction-mode buck
//! converter via Filippov's method", IEEE Trans. Circuits Syst. I 55(4), 2008). What remains out
//! is a commutation in which one event forces another one at the same instant; shooting then falls
//! back on finite differences.
//!
//! The matrix exponential uses scaling and squaring with the diagonal Padé approximant of degree 6
//! (N. J. Higham, *Functions of Matrices*, SIAM 2008, section 10.3). It squares E = e^X − 1, with
//! e^(2X) − 1 = 2·E + E², not e^X: a blocked inductor has a rate of 10¹⁹ 1/s, and beside the 1 of
//! e^X the round-off would hide the slow modes after some 40 squarings.

use super::lu::Lu;
use super::transformer::{find, union};
use super::{
    Circuit, Control, ElementKind, Progress, ReactiveCurve, SwitchingOptions, SwitchingResult,
    Waveform,
};
use crate::{Error, Result};

/// Most segments of a period (count); more point to chattering, where finite differences are not
/// slower.
const MAX_SEGMENTS: usize = 2000;

/// Degree of the numerator and denominator of the Padé approximant.
const DEGREE: usize = 6;

/// Largest 1-norm of the scaled matrix. The relative backward error of the approximant is
/// (6!)²/(12!·13!)·‖A‖¹² ≈ 4e-17 there.
const NORM: f64 = 0.5;

/// Most squarings (count), for a norm of about 10²⁴.
const MAX_SQUARINGS: i32 = 80;

/// Square matrix, row-major.
#[derive(Clone)]
pub(super) struct Matrix {
    pub n: usize,
    pub a: Vec<f64>,
}

impl Matrix {
    pub(super) fn identity(n: usize) -> Self {
        let mut a = vec![0.0; n * n];
        a.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        Self { n, a }
    }

    pub(super) fn times(&self, b: &Self) -> Self {
        let mut out = Self {
            n: self.n,
            a: vec![0.0; self.n * self.n],
        };
        self.times_into(b, &mut out);
        out
    }

    /// Writes `self · b` into `out` (reusing its storage).
    fn times_into(&self, b: &Self, out: &mut Self) {
        let n = self.n;
        out.a.fill(0.0);
        for (row, out_row) in self.a.chunks_exact(n).zip(out.a.chunks_exact_mut(n)) {
            for (&x, b_row) in row.iter().zip(b.a.chunks_exact(n)) {
                if x != 0.0 {
                    for (o, y) in out_row.iter_mut().zip(b_row) {
                        *o += x * y;
                    }
                }
            }
        }
    }

    /// Largest column sum of the magnitudes.
    fn norm(&self) -> f64 {
        let mut sums = vec![0.0; self.n];
        for row in self.a.chunks_exact(self.n) {
            for (s, x) in sums.iter_mut().zip(row) {
                *s += x.abs();
            }
        }
        sums.into_iter().fold(0.0, f64::max)
    }

    /// e^(self·t).
    pub(super) fn exp(&self, t: f64) -> Result<Self> {
        let norm = self.norm() * t;
        if !norm.is_finite() {
            return Err(Error::NonFinite("state matrix".into()));
        }
        let squarings = if norm > NORM {
            ((norm / NORM).log2().ceil() as i32).min(MAX_SQUARINGS)
        } else {
            0
        };
        let n = self.n;
        let scale = t * 0.5f64.powi(squarings);
        let x = Self {
            n,
            a: self.a.iter().map(|a| a * scale).collect(),
        };
        // Padé [6/6] coefficients c_k = (12 − k)! · 6! / (12! · k! · (6 − k)!),
        // evaluated in 4 matrix products instead of 6 (Higham, *Functions of Matrices*, §10.3):
        // U = X·(c_1·I + c_3·X² + c_5·X⁴), V = c_0·I + c_2·X² + c_4·X⁴ + c_6·X⁶,
        // N − D = 2·U, D = V − U, e^X − I = D⁻¹·(2·U).
        const C0: f64 = 1.0;
        const C1: f64 = 1.0 / 2.0;
        const C2: f64 = 5.0 / 44.0;
        const C3: f64 = 1.0 / 66.0;
        const C4: f64 = 1.0 / 792.0;
        const C5: f64 = 1.0 / 15_840.0;
        const C6: f64 = 1.0 / 665_280.0;
        const _: () = assert!(DEGREE == 6);

        let x2 = x.times(&x);
        let x4 = x2.times(&x2);
        let x6 = x4.times(&x2);

        let mut w = Self {
            n,
            a: vec![0.0; n * n],
        };
        let mut den = Self {
            n,
            a: vec![0.0; n * n],
        };
        for (((wi, di), &a2), (&a4, &a6)) in
            w.a.iter_mut()
                .zip(&mut den.a)
                .zip(&x2.a)
                .zip(x4.a.iter().zip(&x6.a))
        {
            *wi = C3 * a2 + C5 * a4;
            *di = C2 * a2 + C4 * a4 + C6 * a6;
        }
        for i in 0..n {
            w.a[i * n + i] += C1;
            den.a[i * n + i] += C0;
        }
        let u = x.times(&w);
        let mut num = Self {
            n,
            a: vec![0.0; n * n],
        };
        for ((ni, di), &ui) in num.a.iter_mut().zip(&mut den.a).zip(&u.a) {
            *ni = 2.0 * ui;
            *di -= ui;
        }

        let lu = Lu::factor_dense(den.a, n)?;
        let mut out = Self {
            n,
            a: vec![0.0; n * n],
        };
        let mut column = vec![0.0; n];
        let (mut work, mut sol) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for j in 0..n {
            for (i, c) in column.iter_mut().enumerate() {
                *c = num.a[i * n + j];
            }
            lu.solve_into(&column, &mut work, &mut sol)?;
            for (i, &v) in sol.iter().enumerate() {
                out.a[i * n + j] = v;
            }
        }
        if squarings > 0 {
            let mut square = w;
            for _ in 0..squarings {
                out.times_into(&out, &mut square);
                for (e, &s) in out.a.iter_mut().zip(&square.a) {
                    *e = 2.0 * *e + s;
                }
            }
        }
        out.a.iter_mut().step_by(n + 1).for_each(|d| *d += 1.0);
        if out.a.iter().all(|v| v.is_finite()) {
            Ok(out)
        } else {
            Err(Error::NonFinite("state transition matrix".into()))
        }
    }
}

/// Sums of the states that no switching changes, as weights of the states: the charge of nodes that
/// only capacitors connect to the rest (Σ ±C·v, e.g. the middle of two capacitors in series or an
/// isolated secondary side with a capacitance to the primary one), and the flux of a loop of
/// inductors (Σ ±L·i, inductors in parallel). The periodic steady state leaves them open; they keep
/// the values of the start state.
///
/// Sources of a current count as a connection, because they change the charge.
///
/// For non-linear elements the sums of the charges q(v) and fluxes ψ(i) are conserved; `end` is the
/// state at which they are linearised (weights C(v), L(i)).
fn conserved(c: &Circuit, end: &[f64]) -> Vec<Vec<f64>> {
    let weight = |k: usize, e: &super::Element| {
        let x = end.get(k).copied().unwrap_or(0.0);
        e.kind.incremental(x).unwrap_or(0.0)
    };
    let states: Vec<_> = c.elements.iter().filter(|e| e.is_state()).collect();
    let nodes = c.nodes.len() + 1;
    let mut laws = Vec::new();
    let mut part: Vec<usize> = (0..nodes).collect();
    for e in &c.elements {
        if !e.kind.is_capacitor() {
            union(&mut part, e.a.0, e.b.0);
        }
    }
    let ground = find(&mut part, 0);
    for p in 0..nodes {
        if find(&mut part, p) != p || p == ground {
            continue;
        }
        let law: Vec<f64> = states
            .iter()
            .enumerate()
            .map(|(k, e)| {
                if !e.kind.is_capacitor() {
                    return 0.0;
                }
                let inside =
                    |n: usize, part: &mut Vec<usize>| f64::from(u8::from(find(part, n) == p));
                weight(k, e) * (inside(e.a.0, &mut part) - inside(e.b.0, &mut part))
            })
            .collect();
        if square(&law) > 0.0 {
            laws.push(law);
        }
    }
    // Forest of the inductors; each further one closes a loop through it.
    let mut parent: Vec<Option<(usize, usize, f64)>> = vec![None; nodes];
    let mut tree: Vec<usize> = (0..nodes).collect();
    let mut edges: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); nodes];
    let mut closing = Vec::new();
    for (j, e) in states.iter().enumerate() {
        if e.kind.is_inductor() && e.a != e.b {
            if find(&mut tree, e.a.0) == find(&mut tree, e.b.0) {
                closing.push((j, e.a.0, e.b.0));
            } else {
                union(&mut tree, e.a.0, e.b.0);
                edges[e.a.0].push((e.b.0, j, 1.0));
                edges[e.b.0].push((e.a.0, j, -1.0));
            }
        }
    }
    let mut depth = vec![usize::MAX; nodes];
    for root in 0..nodes {
        if depth[root] != usize::MAX {
            continue;
        }
        depth[root] = 0;
        let mut open = vec![root];
        while let Some(n) = open.pop() {
            for &(to, j, sign) in &edges[n] {
                if depth[to] == usize::MAX {
                    depth[to] = depth[n] + 1;
                    // Sign of the inductor on the way from `to` to its parent.
                    parent[to] = Some((n, j, -sign));
                    open.push(to);
                }
            }
        }
    }
    for (j, a, b) in closing {
        // From a through the inductor to b and back through the tree.
        let mut law = vec![0.0; states.len()];
        law[j] = 1.0;
        let (mut from, mut to) = (b, a);
        while from != to {
            let up = depth[from] >= depth[to];
            let n = if up { from } else { to };
            let Some((above, k, sign)) = parent[n] else {
                break;
            };
            law[k] += if up { sign } else { -sign };
            if up {
                from = above;
            } else {
                to = above;
            }
        }
        for (k, (y, e)) in law.iter_mut().zip(&states).enumerate() {
            if e.kind.is_inductor() {
                *y *= weight(k, e);
            }
        }
        laws.push(law);
    }
    laws
}

/// The map x(T) = M·x₀ + c of one period.
struct PeriodMap {
    n: usize,
    /// \[M c; 0 1\].
    m: Matrix,
    /// Weights L of the states for sums L·x that a period does not change: the voltages of
    /// capacitor loops and [`conserved`].
    laws: Vec<Vec<f64>>,
}

/// Switch states, and segments of the characteristics of the non-linear elements in element order.
pub(super) type Piece = (Vec<bool>, Vec<usize>);

/// A non-linear element at the crossing of a point of its characteristic: state index, the state there
/// and the ratio of the slopes before and after it.
pub(super) struct Crossing {
    pub state: usize,
    x: f64,
    pub ratio: f64,
}

/// A part of a period in which the circuit is linear.
pub(super) struct Segment {
    pub piece: Piece,
    /// Start in s, a time of the waveforms or a crossing between two of them.
    pub t: f64,
    /// Length in s.
    pub dt: f64,
    /// Crossing at the end.
    pub crossing: Option<Crossing>,
}

/// The parts of `run`, a run of `c` with all points recorded, in which the circuit is linear.
///
/// Errors: [`Error::Unsupported`] for more than `max` parts.
pub(super) fn segments(c: &Circuit, run: &SwitchingResult, max: usize) -> Result<Vec<Segment>> {
    let state = |k: usize| -> Vec<bool> {
        run.on_states
            .iter()
            .map(|s| s.get(k).copied().unwrap_or(false))
            .collect()
    };
    // Non-linear elements: (state index, characteristic, waveform of the state).
    let curves: Vec<(usize, &ReactiveCurve, Vec<f64>)> = run
        .state_elements
        .iter()
        .enumerate()
        .filter_map(|(q, &j)| {
            let kind = &c.elements[j].kind;
            let curve = kind.curve()?;
            let x = if kind.is_capacitor() {
                run.element_voltage(c, j)
            } else {
                run.element_currents[j].clone()
            };
            Some((q, curve, x))
        })
        .collect();
    let mut segments: Vec<Segment> = Vec::new();
    if curves.is_empty() {
        let switched: Vec<usize> = run
            .on_states
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
            .map(|(j, _)| j)
            .collect();
        for k in 1..run.times.len() {
            let t = run.times[k - 1];
            let dt = run.times[k] - t;
            if dt <= 0.0 {
                continue;
            }
            if let Some(last) = segments.last_mut() {
                if switched
                    .iter()
                    .all(|&j| run.on_states[j].get(k).copied().unwrap_or(false) == last.piece.0[j])
                {
                    last.dt += dt;
                    continue;
                }
            }
            segments.push(Segment {
                piece: (state(k), Vec::new()),
                t,
                dt,
                crossing: None,
            });
            if segments.len() > max {
                return Err(Error::Unsupported(format!(
                    "more than {max} switching states in a period"
                )));
            }
        }
        return Ok(segments);
    }
    for k in 1..run.times.len() {
        let t = run.times[k - 1];
        let dt = run.times[k] - t;
        if dt <= 0.0 {
            continue;
        }
        // Points of the characteristics that the step crosses, on the straight line between its
        // ends: (fraction of the step, element, segment after it, crossing).
        let mut crossed = Vec::new();
        for (q, (state, curve, x)) in curves.iter().enumerate() {
            let (x0, x1) = (x[k - 1], x[k]);
            let (mut s, last) = (curve.segment_at(x0), curve.segment_at(x1));
            while s != last {
                let next = if s < last { s + 1 } else { s - 1 };
                let x = curve.x[s.max(next)];
                let ratio = curve.slope(s) / curve.slope(next);
                let f = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let state = *state;
                crossed.push((f, q, next, Crossing { state, x, ratio }));
                s = next;
            }
        }
        crossed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut piece: Piece = (
            state(k),
            curves.iter().map(|c| c.1.segment_at(c.2[k - 1])).collect(),
        );
        let mut from = 0.0;
        for (f, q, next, crossing) in crossed {
            segments.push(Segment {
                piece: piece.clone(),
                t: t + from * dt,
                dt: (f - from) * dt,
                crossing: Some(crossing),
            });
            piece.1[q] = next;
            from = f;
        }
        let rest = (1.0 - from) * dt;
        match segments.last_mut() {
            Some(last) if last.crossing.is_none() && last.piece == piece => last.dt += rest,
            _ => segments.push(Segment {
                piece,
                t: t + from * dt,
                dt: rest,
                crossing: None,
            }),
        }
        if segments.len() > max {
            return Err(Error::Unsupported(format!(
                "more than {max} switching states in a period"
            )));
        }
    }
    Ok(segments)
}

/// State matrices \[A b; 0 0\] of the switching states and segments of the non-linear elements that have
/// occurred, for further periods of the same circuit.
#[derive(Default)]
pub(super) struct StateMatrices {
    known: Vec<(Piece, Matrix)>,
    loops: Vec<Vec<f64>>,
}

/// Collects the switching states of a period, given as one or more runs that follow each other.
struct MapBuilder<'a> {
    c: &'a Circuit,
    m: Option<Matrix>,
    matrices: StateMatrices,
    /// Last state of the runs so far.
    end: Vec<f64>,
    segments: usize,
    max_segments: usize,
}

impl<'a> MapBuilder<'a> {
    fn new(c: &'a Circuit, max_segments: usize) -> Self {
        Self {
            c,
            m: None,
            matrices: StateMatrices::default(),
            end: Vec::new(),
            segments: 0,
            max_segments,
        }
    }

    /// Adds `run`, a run of the circuit with all points recorded.
    ///
    /// Errors: [`Error::Unsupported`] for too many segments; [`Error::NonFinite`] and
    /// [`Error::SingularMatrix`] from the state equations.
    fn add(&mut self, run: &SwitchingResult) -> Result<()> {
        let n = run.state_elements.len();
        // More are an error with the number for the whole period.
        let left = self.max_segments - self.segments;
        let segments = segments(self.c, run, left).map_err(|e| match e {
            Error::Unsupported(_) => Error::Unsupported(format!(
                "more than {} switching states in a period",
                self.max_segments
            )),
            e => e,
        })?;
        self.segments += segments.len();
        let mut m = self.m.take().unwrap_or_else(|| Matrix::identity(n + 1));
        self.end.clone_from(&run.final_state);
        for Segment {
            piece,
            dt,
            crossing,
            ..
        } in segments
        {
            let k = match self.matrices.known.iter().position(|(o, _)| *o == piece) {
                Some(k) => k,
                None => {
                    let e = self.c.state_equations(&piece.0, &piece.1, run.abs_tol)?;
                    self.matrices.loops = e.laws;
                    // d/dt [x; 1] = [A b; 0 0]·[x; 1].
                    let mut a = Vec::with_capacity((n + 1) * (n + 1));
                    for (row, b) in e.a.chunks_exact(n).zip(&e.b) {
                        a.extend_from_slice(row);
                        a.push(*b);
                    }
                    a.resize((n + 1) * (n + 1), 0.0);
                    self.matrices.known.push((piece, Matrix { n: n + 1, a }));
                    self.matrices.known.len() - 1
                }
            };
            m = self.matrices.known[k].1.exp(dt)?.times(&m);
            if let Some(c) = crossing {
                // The flux or charge has no corner at this instant, so a small deviation of it goes
                // on unchanged and the deviation of x changes with the slope:
                // x − x_c → (k₋/k₊)·(x − x_c) (saltation matrix; Leine & Nijmeijer, *Dynamics and
                // Bifurcations of Non-Smooth Mechanical Systems*, 2004, ch. 7).
                let row = &mut m.a[c.state * (n + 1)..(c.state + 1) * (n + 1)];
                row.iter_mut().for_each(|v| *v *= c.ratio);
                row[n] += (1.0 - c.ratio) * c.x;
            }
        }
        self.m = Some(m);
        Ok(())
    }

    /// The map of the runs so far; the next run starts a new one.
    fn finish(&mut self) -> Result<PeriodMap> {
        let m = self
            .m
            .take()
            .ok_or_else(|| Error::InvalidParameter("a period without a run".into()))?;
        let mut laws = conserved(self.c, &self.end);
        laws.extend(self.matrices.loops.iter().cloned());
        Ok(PeriodMap {
            n: m.n - 1,
            m,
            laws,
        })
    }
}

/// The period map for the switching sequence of `run`, a run of `c` over one period with all points
/// recorded. Its c holds for constant sources only.
///
/// Errors: those of [`MapBuilder::add`], with [`MAX_SEGMENTS`].
fn period_map(c: &Circuit, run: &SwitchingResult) -> Result<PeriodMap> {
    let mut b = MapBuilder::new(c, MAX_SEGMENTS);
    b.add(run)?;
    b.finish()
}

impl PeriodMap {
    /// The matrix M − I (row-major, n × n).
    ///
    /// A capacitor loop keeps the sum L·x of its capacitor voltages, so that L·(M − I) = 0 and the
    /// matrix is singular. The start states of a period satisfy the loop laws, a Newton step Δx must
    /// keep them: −LᵀL is added for every loop. It makes the matrix regular and gives L·Δx = 0 for a
    /// right side with L·r = 0. The same holds for the charges and fluxes of [`conserved`].
    fn newton_matrix(&self) -> Vec<f64> {
        let n = self.n;
        let mut out = Vec::with_capacity(n * n);
        for row in self.m.a.chunks_exact(n + 1).take(n) {
            out.extend_from_slice(&row[..n]);
        }
        out.iter_mut().step_by(n + 1).for_each(|d| *d -= 1.0);
        for l in &self.laws {
            let size = square(l);
            for (row, y) in out.chunks_exact_mut(n).zip(l) {
                for (m, z) in row.iter_mut().zip(l) {
                    *m -= y * z / size;
                }
            }
        }
        out
    }

    /// c of the map for constant sources.
    fn constant_drive(&self) -> Vec<f64> {
        let rows = self.m.a.chunks_exact(self.n + 1).take(self.n);
        rows.map(|r| r[self.n]).collect()
    }

    /// The state with x = M·x + c for `drive` = c. `end` is a state that satisfies the laws.
    fn fixed_point(&self, drive: &[f64], end: &[f64]) -> Result<Vec<f64>> {
        let mut rhs: Vec<f64> = drive.iter().map(|c| -c).collect();
        for l in &self.laws {
            // L·x of the loop, which the end of the run satisfies.
            let s: f64 = l.iter().zip(end).map(|(y, x)| y * x).sum();
            for (r, y) in rhs.iter_mut().zip(l) {
                *r -= y * s / square(l);
            }
        }
        Lu::factor_dense(self.newton_matrix(), self.n)?.solve(&rhs)
    }
}

fn square(l: &[f64]) -> f64 {
    l.iter().map(|y| y * y).sum()
}

/// The matrix M − I of the shooting method with the monodromy matrix M for the switching sequence of
/// `run`, a run of `c` over one period with all points recorded. `matrices` keeps the state matrices of
/// `c` from one call to the next.
///
/// Errors: those of [`period_map`].
pub(super) fn newton_matrix(
    c: &Circuit,
    run: &SwitchingResult,
    matrices: &mut StateMatrices,
) -> Result<Vec<f64>> {
    let mut b = MapBuilder::new(c, MAX_SEGMENTS);
    std::mem::swap(&mut b.matrices, matrices);
    let map = b.add(run).and_then(|()| b.finish());
    std::mem::swap(&mut b.matrices, matrices);
    Ok(map?.newton_matrix())
}

/// The start state with x(T) = x(0) for the switching sequence of `run`: x₀ = (I − M)⁻¹·c. The
/// integration does not take part, so its tolerance does not limit the result.
///
/// Errors: [`Error::Unsupported`] for a source that is not constant, and those of [`period_map`].
fn fixed_point(c: &Circuit, run: &SwitchingResult) -> Result<Vec<f64>> {
    let varies = |e: &&super::Element| {
        matches!(&e.kind, ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w)
            if !matches!(w, Waveform::Dc { .. }))
    };
    if let Some(e) = c.elements.iter().find(varies) {
        return Err(Error::Unsupported(format!(
            "{}: the period map of a source that is not constant",
            e.name
        )));
    }
    let map = period_map(c, run)?;
    let drive = map.constant_drive();
    map.fixed_point(&drive, &run.final_state)
}

/// Start state of the periodic steady state of `c` with constant sources, for calculations that
/// settle on their own after it: the fixed point for a switching sequence, the sequence of a run from
/// there, and so on, until the state changes by at most `tol`·max(|x|, 1).
///
/// Other than shooting it needs no small residual of the integration, which circuits with
/// oscillations of a high quality factor far above the switching frequency (filters with parasitics)
/// do not reach. Few sequences are needed: only the instants of the diodes change.
///
/// Errors: [`Error::NoConvergence`] after `rounds` sequences; [`Error::Unsupported`] for a source
/// that is not constant; [`Error::Cancelled`]; [`Error::SingularMatrix`] and [`Error::NonFinite`].
pub(crate) fn periodic_start(
    c: &Circuit,
    opts: &SwitchingOptions,
    tol: f64,
    rounds: usize,
    observer: &mut dyn FnMut(Progress) -> Control,
) -> Result<Vec<f64>> {
    if !c.elements.iter().any(super::Element::is_state) {
        return Ok(Vec::new());
    }
    let mut x: Option<Vec<f64>> = None;
    for _ in 0..rounds {
        let run = c.switching_transient_observed(opts, x.as_deref(), observer)?;
        let new = fixed_point(c, &run)?;
        let settled = x.is_some_and(|x| {
            x.iter()
                .zip(&new)
                .all(|(a, b)| (a - b).abs() <= tol * b.abs().max(1.0))
        });
        if settled {
            return Ok(new);
        }
        x = Some(new);
    }
    Err(Error::NoConvergence { iterations: rounds })
}

/// Runs `c` through the instants `bounds` (s, ascending, at least two), one run from each to the next
/// with `opts` for all else, and gives every result to `each`: a long run whose waveforms need not be
/// kept. The first run starts from `x0`. A bound at the instant of a gate edge hides that edge from
/// [`SwitchingResult::events`]. Returns the last state.
pub(crate) fn run_in_parts(
    c: &Circuit,
    opts: &SwitchingOptions,
    bounds: &[f64],
    x0: Option<&[f64]>,
    observer: &mut dyn FnMut(Progress) -> Control,
    each: &mut dyn FnMut(SwitchingResult) -> Result<()>,
) -> Result<Vec<f64>> {
    let mut x = x0.map(<[f64]>::to_vec);
    for b in bounds.windows(2) {
        let mut o = *opts;
        (o.t_start, o.t_stop) = (b[0], b[1]);
        let run = c.switching_transient_observed(&o, x.as_deref(), observer)?;
        x = Some(run.final_state.clone());
        each(run)?;
    }
    Ok(x.unwrap_or_default())
}

/// State at the first point of `run`: after a redistribution in capacitor loops.
fn start_state(c: &Circuit, run: &SwitchingResult) -> Vec<f64> {
    let at = |n: super::NodeId| n.0.checked_sub(1).map_or(0.0, |k| run.node_voltages[k][0]);
    run.state_elements
        .iter()
        .map(|&j| match &c.elements[j] {
            e if e.kind.is_capacitor() => at(e.a) - at(e.b),
            _ => run.element_currents[j][0],
        })
        .collect()
}

/// [`periodic_start`] for a long period with many switching cycles: the period from `bounds`' first to
/// its last instant is calculated in parts ([`run_in_parts`]), up to `max_segments` switching states are
/// allowed, and the sources need not be constant. For those, c = x(T) − M·x(0) comes from the
/// integration, whose tolerance then limits the result. `seen` gets every part of every round.
///
/// Errors: as [`periodic_start`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn long_periodic_start(
    c: &Circuit,
    opts: &SwitchingOptions,
    bounds: &[f64],
    max_segments: usize,
    tol: f64,
    rounds: usize,
    observer: &mut dyn FnMut(Progress) -> Control,
    seen: &mut dyn FnMut(&SwitchingResult),
) -> Result<Vec<f64>> {
    let constant = c.elements.iter().all(|e| match &e.kind {
        ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
            matches!(w, Waveform::Dc { .. })
        }
        _ => true,
    });
    if !c.elements.iter().any(super::Element::is_state) {
        run_in_parts(c, opts, bounds, None, observer, &mut |run| {
            seen(&run);
            Ok(())
        })?;
        return Ok(Vec::new());
    }
    let mut x: Option<Vec<f64>> = None;
    for _ in 0..rounds {
        let mut map = MapBuilder::new(c, max_segments);
        let mut first: Option<Vec<f64>> = None;
        let end = run_in_parts(c, opts, bounds, x.as_deref(), observer, &mut |run| {
            seen(&run);
            first.get_or_insert_with(|| start_state(c, &run));
            map.add(&run)
        })?;
        let map = map.finish()?;
        let mut drive = map.constant_drive();
        if !constant {
            let x_0 = first.unwrap_or_default();
            let rows = map.m.a.chunks_exact(map.n + 1);
            for ((d, row), e) in drive.iter_mut().zip(rows).zip(&end) {
                *d = e - row.iter().zip(&x_0).map(|(m, x)| m * x).sum::<f64>();
            }
        }
        let new = map.fixed_point(&drive, &end)?;
        let settled = x.is_some_and(|x| {
            x.iter()
                .zip(&new)
                .all(|(a, b)| (a - b).abs() <= tol * b.abs().max(1.0))
        });
        if settled {
            return Ok(new);
        }
        x = Some(new);
    }
    Err(Error::NoConvergence { iterations: rounds })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{
        periodic_steady_state, NodeId, PeriodicMode, PeriodicOptions, Pwm, SwitchingOptions,
    };

    const T: f64 = 10e-6;

    fn dc(value: f64) -> Waveform {
        Waveform::Dc { value }
    }

    fn start(c: &Circuit) -> Vec<f64> {
        let mut o = SwitchingOptions::new(T, T / 200.0);
        o.t_break = T;
        o.rel_tol = 1e-7;
        periodic_start(c, &o, 1e-6, 10, &mut |_| Control::Continue).unwrap()
    }

    /// Two inductors in parallel keep the difference of their fluxes, two capacitors in series the
    /// charge between them, whatever the start state is.
    #[test]
    fn start_state_keeps_the_flux_and_the_charge() {
        let mut c = Circuit::new();
        let [p, sw, o, m] = ["p", "sw", "o", "m"].map(|n| c.add_node(n));
        let g = Pwm::new(1.0 / T, 0.5);
        c.voltage_source("V", p, NodeId::GROUND, dc(100.0))
            .switch("S1", p, sw, 1e-3, 1e8, g.clone())
            .switch("S2", sw, NodeId::GROUND, 1e-3, 1e8, g.complement())
            .inductor("L1", o, sw, 100e-6, -4.0)
            .inductor("L2", sw, o, 50e-6, 1.0)
            .resistor("R", o, NodeId::GROUND, 10.0)
            .capacitor("C1", sw, m, 2e-9, 30.0)
            .capacitor("C2", NodeId::GROUND, m, 1e-9, 10.0);
        let x = start(&c);
        // Flux difference 100 µH·4 A − 50 µH·1 A, charge −2 nF·30 V − 1 nF·10 V.
        assert!((-100.0 * x[0] - 50.0 * x[1] - 350.0).abs() < 1e-3, "{x:?}");
        assert!((2.0 * x[2] + x[3] - 70.0).abs() < 1e-3, "{x:?}");
        // The sum of the currents is that of one inductor of 33.3 µH: mean 5 A.
        assert!((x[1] - x[0] - 5.0).abs() < 4.0, "{x:?}");
    }

    /// A half bridge feeds R and L: i(0) = V/R·(e^(D·T/τ) − 1)/(e^(T/τ) − 1), τ = L/R.
    #[test]
    fn start_state_of_a_chopper_in_closed_form() {
        let (v, r, l, d) = (100.0, 5.0, 100e-6, 0.3);
        let mut c = Circuit::new();
        let [p, sw, x] = ["p", "sw", "x"].map(|n| c.add_node(n));
        let g = Pwm::new(1.0 / T, d);
        c.voltage_source("V", p, NodeId::GROUND, dc(v))
            .switch("S1", p, sw, 1e-6, 1e9, g.clone())
            .switch("S2", sw, NodeId::GROUND, 1e-6, 1e9, g.complement())
            .inductor("L", sw, x, l, 0.0)
            .resistor("R", x, NodeId::GROUND, r);
        let k = T * r / l;
        let want = v / r * (d * k).exp_m1() / k.exp_m1();
        let got = start(&c)[0];
        assert!((got / want - 1.0).abs() < 1e-5, "{got} {want}");
    }

    /// Buck converter with a diode and an input filter; two capacitors in parallel form a loop, in
    /// which one state follows from the other. Reference: integration until the state repeats.
    #[test]
    fn start_state_equals_brute_force() {
        let mut c = Circuit::new();
        let [q, p, sw, out, b] = ["q", "p", "sw", "out", "b"].map(|n| c.add_node(n));
        c.voltage_source("V", q, NodeId::GROUND, dc(100.0))
            .inductor("Lf", q, p, 5e-6, 5.0)
            .resistor("Rf", q, p, 3.0)
            .capacitor("Cf", p, NodeId::GROUND, 10e-6, 100.0)
            .switch("S", p, sw, 10e-3, 1e8, Pwm::new(1.0 / T, 0.4))
            .diode("D", NodeId::GROUND, sw, 20e-3, 1e8, 0.8)
            .inductor("L", sw, out, 50e-6, 10.0)
            .capacitor("C1", out, NodeId::GROUND, 20e-6, 40.0)
            .capacitor("C2", out, b, 10e-6, 40.0)
            .voltage_source("short", b, NodeId::GROUND, dc(0.0))
            .resistor("R", out, NodeId::GROUND, 4.0);
        let mut o = PeriodicOptions::new(PeriodicMode::BruteForce, T / 200.0);
        o.rel_tol = 1e-7;
        o.ss_tol = 1e-7;
        let want = periodic_steady_state(&c, T, None, &o).unwrap().x0;
        for (got, want) in start(&c).iter().zip(&want) {
            assert!(
                (got - want).abs() < 1e-4 * want.abs().max(1.0),
                "{got} {want}"
            );
        }
    }

    /// A damped oscillator and a stiff decay, e^(A·t) in closed form.
    #[test]
    fn exponential_in_closed_form() {
        let (sigma, w, stiff) = (3e4f64, 2e6f64, 1e13f64);
        let a = Matrix {
            n: 3,
            a: vec![-sigma, w, 0.0, -w, -sigma, 0.0, 0.0, 0.0, -stiff],
        };
        let t = 7e-6;
        let e = a.exp(t).unwrap();
        let d = (-sigma * t).exp();
        let want = [
            d * (w * t).cos(),
            d * (w * t).sin(),
            0.0,
            -d * (w * t).sin(),
            d * (w * t).cos(),
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        for (x, y) in e.a.iter().zip(want) {
            assert!((x - y).abs() < 1e-11, "{x} {y}");
        }
    }

    /// Two capacitors C with 1 V and 0 V over R, and an inductor that a blocked switch stops at the
    /// rate 1e19 1/s, fed by the first: the sum of the voltages stays, the difference decays with
    /// 2/(R·C). In closed form after 45 squarings.
    #[test]
    fn slow_modes_beside_a_blocked_inductor() {
        let (g, stiff, t) = (1e5f64, 1e19f64, 3e-6);
        let a = Matrix {
            n: 3,
            a: vec![-g, g, 0.0, g, -g, 0.0, 1e6, 0.0, -stiff],
        };
        let e = a.exp(t).unwrap();
        let d = (-2.0 * g * t).exp();
        for (x, y) in [(e.a[0], 0.5 * (1.0 + d)), (e.a[3], 0.5 * (1.0 - d))] {
            assert!((x - y).abs() < 1e-11, "{x} {y}");
        }
    }

    /// Two inductors in series as the input filter of the same kind of converter: one current follows
    /// from the other. Reference: one inductor with the sum.
    #[test]
    fn start_state_with_an_inductor_cut_set() {
        let build = |split: bool| {
            let mut c = Circuit::new();
            let [q, x, p, sw, out] = ["q", "x", "p", "sw", "out"].map(|n| c.add_node(n));
            c.voltage_source("V", q, NodeId::GROUND, dc(100.0));
            if split {
                c.inductor("La", q, x, 2e-6, 0.0)
                    .inductor("Lb", x, p, 3e-6, 0.0);
            } else {
                c.inductor("La", q, p, 5e-6, 0.0)
                    .resistor("none", x, NodeId::GROUND, 1.0);
            }
            c.capacitor("Cf", p, NodeId::GROUND, 10e-6, 100.0)
                .switch("S", p, sw, 10e-3, 1e8, Pwm::new(1.0 / T, 0.4))
                .diode("D", NodeId::GROUND, sw, 20e-3, 1e8, 0.8)
                .inductor("L", sw, out, 50e-6, 10.0)
                .capacitor("C", out, NodeId::GROUND, 20e-6, 40.0)
                .resistor("R", out, NodeId::GROUND, 4.0);
            start(&c)
        };
        let (split, one) = (build(true), build(false));
        assert!((split[0] - split[1]).abs() < 1e-6 * one[0].abs().max(1.0));
        for (a, b) in split[1..].iter().zip(&one) {
            assert!((a - b).abs() < 1e-4 * b.abs().max(1.0), "{a} {b}");
        }
    }
}
