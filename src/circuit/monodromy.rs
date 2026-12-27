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
use super::{Circuit, Control, ElementKind, Progress, SwitchingOptions, SwitchingResult, Waveform};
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
struct Matrix {
    n: usize,
    a: Vec<f64>,
}

impl Matrix {
    fn identity(n: usize) -> Self {
        let mut a = vec![0.0; n * n];
        a.iter_mut().step_by(n + 1).for_each(|x| *x = 1.0);
        Self { n, a }
    }

    fn times(&self, b: &Self) -> Self {
        let n = self.n;
        let mut a = vec![0.0; n * n];
        for (row, out) in self.a.chunks_exact(n).zip(a.chunks_exact_mut(n)) {
            for (&x, b_row) in row.iter().zip(b.a.chunks_exact(n)) {
                if x != 0.0 {
                    for (o, y) in out.iter_mut().zip(b_row) {
                        *o += x * y;
                    }
                }
            }
        }
        Self { n, a }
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
    fn exp(&self, t: f64) -> Result<Self> {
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
        // N(X) = Σ c_k·X^k, D(X) = N(−X), e^X − 1 = D⁻¹·(N − D).
        let mut power = Self::identity(n);
        let mut num = Self {
            n,
            a: vec![0.0; n * n],
        };
        let mut den = power.clone();
        let mut c = 1.0;
        for k in 1..=DEGREE {
            c *= (DEGREE + 1 - k) as f64 / (k * (2 * DEGREE + 1 - k)) as f64;
            power = power.times(&x);
            let odd = k % 2 == 1;
            for ((p, q), y) in num.a.iter_mut().zip(&mut den.a).zip(&power.a) {
                if odd {
                    *p += 2.0 * c * y;
                    *q -= c * y;
                } else {
                    *q += c * y;
                }
            }
        }
        let lu = Lu::factor_dense(den.a, n)?;
        let mut out = Self {
            n,
            a: vec![0.0; n * n],
        };
        let mut column = vec![0.0; n];
        for j in 0..n {
            for (i, c) in column.iter_mut().enumerate() {
                *c = num.a[i * n + j];
            }
            for (i, v) in lu.solve(&column)?.into_iter().enumerate() {
                out.a[i * n + j] = v;
            }
        }
        for _ in 0..squarings {
            let square = out.times(&out);
            for (e, s) in out.a.iter_mut().zip(square.a) {
                *e = 2.0 * *e + s;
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
fn conserved(c: &Circuit) -> Vec<Vec<f64>> {
    let states: Vec<_> = c.elements.iter().filter(|e| e.is_state()).collect();
    let nodes = c.nodes.len() + 1;
    let mut laws = Vec::new();
    let mut part: Vec<usize> = (0..nodes).collect();
    for e in &c.elements {
        if !matches!(e.kind, ElementKind::Capacitor { .. }) {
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
            .map(|e| match e.kind {
                ElementKind::Capacitor { c, .. } => {
                    let inside =
                        |n: usize, part: &mut Vec<usize>| f64::from(u8::from(find(part, n) == p));
                    c * (inside(e.a.0, &mut part) - inside(e.b.0, &mut part))
                }
                _ => 0.0,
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
        if matches!(e.kind, ElementKind::Inductor { .. }) && e.a != e.b {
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
        for (y, e) in law.iter_mut().zip(&states) {
            if let ElementKind::Inductor { l, .. } = e.kind {
                *y *= l;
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

/// The period map for the switching sequence of `run`, a run of `c` over one period with all points
/// recorded. Its c holds for constant sources only.
///
/// Errors: [`Error::Unsupported`] for more than [`MAX_SEGMENTS`] segments; [`Error::NonFinite`] and
/// [`Error::SingularMatrix`] from the state equations.
fn period_map(c: &Circuit, run: &SwitchingResult) -> Result<PeriodMap> {
    let n = run.state_elements.len();
    let state = |k: usize| -> Vec<bool> {
        run.on_states
            .iter()
            .map(|s| s.get(k).copied().unwrap_or(false))
            .collect()
    };
    let mut segments: Vec<(Vec<bool>, f64)> = Vec::new();
    for k in 1..run.times.len() {
        let dt = run.times[k] - run.times[k - 1];
        if dt <= 0.0 {
            continue;
        }
        let on = state(k);
        match segments.last_mut() {
            Some((last, t)) if *last == on => *t += dt,
            _ => segments.push((on, dt)),
        }
        if segments.len() > MAX_SEGMENTS {
            return Err(Error::Unsupported(format!(
                "more than {MAX_SEGMENTS} switching states in a period"
            )));
        }
    }
    let mut matrices: Vec<(Vec<bool>, Matrix)> = Vec::new();
    let mut m = Matrix::identity(n + 1);
    let mut loops = Vec::new();
    for (on, dt) in segments {
        let k = match matrices.iter().position(|(o, _)| *o == on) {
            Some(k) => k,
            None => {
                let e = c.state_equations(&on, run.abs_tol)?;
                loops = e.laws;
                // d/dt [x; 1] = [A b; 0 0]·[x; 1].
                let mut a = Vec::with_capacity((n + 1) * (n + 1));
                for (row, b) in e.a.chunks_exact(n).zip(&e.b) {
                    a.extend_from_slice(row);
                    a.push(*b);
                }
                a.resize((n + 1) * (n + 1), 0.0);
                matrices.push((on, Matrix { n: n + 1, a }));
                matrices.len() - 1
            }
        };
        m = matrices[k].1.exp(dt)?.times(&m);
    }
    let mut laws = conserved(c);
    laws.append(&mut loops);
    Ok(PeriodMap { n, m, laws })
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
}

fn square(l: &[f64]) -> f64 {
    l.iter().map(|y| y * y).sum()
}

/// The matrix M − I of the shooting method with the monodromy matrix M for the switching sequence of
/// `run`, a run of `c` over one period with all points recorded.
///
/// Errors: those of [`period_map`].
pub(super) fn newton_matrix(c: &Circuit, run: &SwitchingResult) -> Result<Vec<f64>> {
    Ok(period_map(c, run)?.newton_matrix())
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
    let n = map.n;
    let mut rhs: Vec<f64> = map.m.a.chunks_exact(n + 1).take(n).map(|r| -r[n]).collect();
    for l in &map.laws {
        // L·x of the loop, which the end of the run satisfies.
        let s: f64 = l.iter().zip(&run.final_state).map(|(y, x)| y * x).sum();
        for (r, y) in rhs.iter_mut().zip(l) {
            *r -= y * s / square(l);
        }
    }
    Lu::factor_dense(map.newton_matrix(), n)?.solve(&rhs)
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
    /// which one state follows from the other. Reference: shooting with finite differences.
    #[test]
    fn start_state_equals_shooting_with_finite_differences() {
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
        let mut o = PeriodicOptions::new(PeriodicMode::Shooting, T / 200.0);
        o.rel_tol = 1e-7;
        o.ss_tol = 1e-7;
        let want = periodic_steady_state(&c, T, None, &o).unwrap().x0;
        assert!(want.len() <= crate::circuit::MAX_FD_STATES);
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
