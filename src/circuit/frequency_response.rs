//! Small-signal frequency response of a switched circuit around its periodic steady state
//! (jouleon/jouleon#427): the gain and phase from a small sine in a source, a duty cycle, a phase shift or
//! a switching frequency to any voltage or current, the input and output impedance, and
//! ([`loop_gain`]) the loop gain of a closed loop with its margins.
//!
//! # Method
//!
//! Nothing is averaged. Between two switching instants the circuit is linear,
//! dx/dt = A·x + b·u, and the small signal û·e^(jωt) gives a deviation of the form
//! x̃(t) = w(t)·e^(jωt), where w has the period T of the steady state (Floquet's theorem for a linear
//! system with periodic coefficients). With x̂ = (jω − A)⁻¹·b·û a segment of the length Δt takes w to
//!
//! ```text
//! w₊ = e^(A·Δt)·e^(−jω·Δt)·(w − x̂) + x̂
//! ```
//!
//! exactly. The instants at which the circuit changes move, too. One that comes later by δt extends the
//! time of the old circuit, with the derivatives dx/dt before (f₋) and after (f₊) the instant in the
//! steady state:
//!
//! ```text
//! w₊ = w + (f₋ − f₊)·δt·e^(−jωt)
//! ```
//!
//! and an output jumps from y₋ to y₊ later, too. The condition w(T) = w(0) gives w, and the result is the
//! component at ω of the output, (1/T)·∫ỹ·e^(−jωt)·dt over a period, which contains the sampling by the
//! switching instants. References: S. R. Sanders et al., "Generalized averaging method for power
//! conversion circuits", IEEE Trans. Power Electron. 6(2), 1991 (the same component from an averaged model); R. D.
//! Middlebrook, S. Ćuk, "A general unified approach to modelling switching-converter power stages",
//! IEEE PESC 1976, for the averaged model that it agrees with far below f_sw; D. Maksimović, R. Zane,
//! IEEE Trans. Power Electron. 22(6), 2007, for the deviation at a moved instant.
//!
//! A duty cycle, a phase shift or a frequency gives δt of a gate edge. All other instants move with the
//! state: a diode, IGBT or thyristor changes where its current or forward voltage g reaches its limit, and
//! a non-linear inductor or capacitor where it reaches a corner of its characteristic, so that
//!
//! ```text
//! δt = −(∂g/∂x·w + ĝ_u)/ġ
//! ```
//!
//! with the direct effect ĝ_u of the signal and the slope ġ in the steady state (saltation matrix; R. I. Leine,
//! H. Nijmeijer, "Dynamics and Bifurcations of Non-Smooth Mechanical Systems", Springer 2004, ch. 7). A change
//! often forces others: the current zero of one diode pair of a rectifier turns on the other pair.
//! What follows within a millionth of a period is one change with one δt.
//!
//! The phase of a frequency signal is its integral, so that all edges move by −T·f̂/(jω) together. With
//! constant sources this is a common shift of the time, which the circuit does not see. The calculation runs in
//! the shifted time, x(t) = X(t − δt(t)) + v(t) with the steady state X, where only
//!
//! ```text
//! dv/dt = A·v + Ẋ·dδt/dt = A·v − T·f̂·Ẋ·e^(jωt)
//! ```
//!
//! is left: otherwise the rounding of the steady state, divided by ω, would cover the result at low
//! frequencies.
//!
//! # Limits
//!
//! - Small signals: the result is the linearisation at the steady state. Near the boundary between
//!   continuous and discontinuous current the linear range is small.
//! - The response at f says nothing about the components at n/T ± f that a sine also causes. At a multiple
//!   of 1/(2·T) these fall together with f, and the measured value would depend on the phase of the sine.
//! - Two devices that reach their limits at the same instant for different reasons, as in two equal
//!   converters in parallel, have no common δt: that is an error.
//! - A gate edge that another gate signal shares, which the signal does not move, has no
//!   linearisation: the result would depend on the direction of the shift. That is an error.

use serde::{Deserialize, Serialize};

use super::ac::{Complex, MAX_AC_POINTS};
use super::monodromy::{segments, Matrix, Piece, Segment};
use super::switching::PieceEquations;
use super::{Circuit, ControlSignal, ElementKind, NodeId, PeriodicSolution, Pwm, Waveform};
use crate::{Error, Result};

mod loop_gain;

pub use loop_gain::{loop_gain, LoopGain, LoopGainOptions, LoopMargins, MAX_LOOP_FREQUENCIES};

/// Most parts of a period with constant switch states (count).
pub const MAX_RESPONSE_SEGMENTS: usize = 20_000;

/// Largest distance of a switching event from a gate edge that belongs to it, in periods of the gate
/// signal.
const EDGE_TOL: f64 = 1e-6;

/// Longest time from a change of the circuit to others that it forces, as a fraction of the period of the
/// steady state (dimensionless): transients of leakage inductances and off-state resistances.
const CHAIN: f64 = 1e-6;

/// Largest distance in time at which a device counts as at its limit, as a fraction of the period.
const AT_LIMIT: f64 = 1e-3;

/// Largest relative difference of the shifts of two devices that change at the same instant for the
/// same reason (dimensionless).
const SAME_SHIFT: f64 = 1e-2;

/// When a pulse-width modulator reads its small signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PwmSampling {
    /// At the edge itself: comparison of the signal with a sawtooth (natural sampling). This is the
    /// modulator of the averaged models.
    #[default]
    Natural,
    /// At the start of each period (regular sampling), as the duty register of a digital controller
    /// without computation delay. The edge follows later by the time from the start of the period,
    /// which adds that delay.
    PeriodStart,
}

/// Where the small sine goes in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Injection {
    /// Added to the value of the voltage or current source with this name (per V or per A).
    Source {
        /// Element name.
        element: String,
    },
    /// A current into the circuit, taken from the node `from` and fed into the node `into` (per A). The
    /// voltage between them is the impedance ([`output_impedance`]).
    Current {
        /// Node that the current leaves.
        from: NodeId,
        /// Node that the current enters.
        into: NodeId,
    },
    /// Added to the duty cycle of the reference signal of these gates (per 1): the falling edge of a normal and
    /// the turn-on of a complementary gate signal move.
    Duty {
        /// Names of the switched elements, both of a phase leg.
        gates: Vec<String>,
        /// When the modulator reads the duty cycle.
        #[serde(default)]
        sampling: PwmSampling,
    },
    /// Added to the phase shift of the gate signals (per period, positive later): all their edges move.
    Phase {
        /// Names of the switched elements.
        gates: Vec<String>,
        /// When the modulator reads the phase shift.
        #[serde(default)]
        sampling: PwmSampling,
    },
    /// Added to the frequency of the gate signals (per Hz): their phase is the integral of the
    /// frequency.
    Frequency {
        /// Names of the switched elements, normally all of the converter.
        gates: Vec<String>,
    },
}

impl Injection {
    /// The gates that move, and how the modulator reads its signal.
    fn gates(&self) -> Option<(&[String], PwmSampling)> {
        match self {
            Injection::Source { .. } | Injection::Current { .. } => None,
            Injection::Duty { gates, sampling } | Injection::Phase { gates, sampling } => {
                Some((gates, *sampling))
            }
            Injection::Frequency { gates } => Some((gates, PwmSampling::Natural)),
        }
    }
}

/// Result of [`frequency_response`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyResponse {
    /// Frequencies in Hz.
    pub f: Vec<f64>,
    /// `outputs[j][k]`: output j (V or A) per unit of the injected signal at `f[k]`, magnitude and phase
    /// as a complex number.
    pub outputs: Vec<Vec<Complex>>,
}

/// Solves the dense complex system `a`·X = `b` (row-major, n × n and n × m) in place; `b` becomes X.
fn solve_complex(a: &mut [Complex], b: &mut [Complex], n: usize, m: usize) -> Result<()> {
    for k in 0..n {
        let size = |r: usize| a[r * n + k].abs();
        let p = (k..n)
            .max_by(|&x, &y| size(x).total_cmp(&size(y)))
            .unwrap_or(k);
        if !(size(p) > 0.0 && a[p * n + k].is_finite()) {
            return Err(Error::SingularMatrix);
        }
        if p != k {
            for q in 0..n {
                a.swap(k * n + q, p * n + q);
            }
            for q in 0..m {
                b.swap(k * m + q, p * m + q);
            }
        }
        for r in k + 1..n {
            let l = a[r * n + k] / a[k * n + k];
            if l == Complex::ZERO {
                continue;
            }
            for q in k..n {
                a[r * n + q] = a[r * n + q] - l * a[k * n + q];
            }
            for q in 0..m {
                b[r * m + q] = b[r * m + q] - l * b[k * m + q];
            }
        }
    }
    for k in (0..n).rev() {
        for q in 0..m {
            let mut v = b[k * m + q];
            for r in k + 1..n {
                v = v - a[k * n + r] * b[r * m + q];
            }
            b[k * m + q] = v / a[k * n + k];
        }
    }
    Ok(())
}

fn cis(x: f64) -> Complex {
    Complex::new(x.cos(), x.sin())
}

fn real(x: f64) -> Complex {
    Complex::new(x, 0.0)
}

/// An output as a combination of the values z of a solution ([`PieceEquations`]).
struct Output(Vec<(usize, f64)>);

impl Output {
    fn of(&self, z: &[f64]) -> f64 {
        self.0.iter().map(|&(k, s)| s * z[k]).sum()
    }
}

/// What moves an instant.
enum Cause {
    /// Nothing: a gate edge that the signal does not move.
    Fixed,
    /// The signal at a gate: δt per unit of a duty cycle or phase shift is the `period` (s) of the gate
    /// signal; the modulator reads the signal `lag` (s) before the edge.
    Signal { period: f64, lag: f64 },
    /// The state: δt = `x`·w + `u`.0 + `u`.1·jω (s).
    State { x: Vec<f64>, u: (f64, f64) },
}

/// Start of a change of the circuit.
struct Start {
    cause: Cause,
    /// f₋ per state.
    f: Vec<f64>,
}

/// End of a change of the circuit.
struct End {
    /// f₊ per state.
    f: Vec<f64>,
    /// y₋ − y₊ per output over the whole change.
    y: Vec<f64>,
}

/// A part of the period in which the circuit is linear.
struct Part {
    /// Index in [`Response::pieces`].
    piece: usize,
    dt: f64,
    /// e^(A·dt).
    phi: Matrix,
    /// Change that starts before this part.
    start: Option<Start>,
    /// Change that ends before this part, with that start or an earlier one.
    end: Option<End>,
    /// Steady state in this part, for a calculation in shifted time.
    steady: Option<Rates>,
}

/// Derivative Ẋ of the steady state in a part.
struct Rates {
    /// At the end.
    end: Vec<f64>,
    /// ∫Ẋ·dt over the part.
    rise: Vec<f64>,
}

impl Rates {
    /// From the derivative at the start with Ẋ(t) = e^(A·t)·Ẋ(0), for constant sources.
    fn new(p: &PieceEquations, phi: &Matrix, start: &[f64], dt: f64) -> Result<Self> {
        let n = start.len();
        let end = (phi.a.chunks_exact(n.max(1)))
            .map(|row| row.iter().zip(start).map(|(a, b)| a * b).sum())
            .collect();
        // d/dt (rise, 1) = (A·rise + Ẋ(0), 0).
        let mut m = Matrix {
            n: n + 1,
            a: vec![0.0; (n + 1) * (n + 1)],
        };
        for r in 0..n {
            m.a[r * (n + 1)..][..n].copy_from_slice(&p.a[r * n..][..n]);
            m.a[r * (n + 1) + n] = start[r];
        }
        let m = m.exp(dt)?;
        let rise = (0..n).map(|r| m.a[r * (n + 1) + n]).collect();
        Ok(Self { end, rise })
    }
}

/// The linearised period of a circuit.
struct Response {
    n: usize,
    period: f64,
    pieces: Vec<PieceEquations>,
    parts: Vec<Part>,
    /// Derivative of the state after the period over the one at its start.
    around: Matrix,
    outputs: Vec<Output>,
    /// The signal is a frequency: the edges move with its integral.
    integrated: bool,
    /// Period (s) of the common shift −T·f̂/(jω) of the time in which the calculation runs, 0 without one.
    common: f64,
}

impl Response {
    fn new(
        c: &Circuit,
        steady: &PeriodicSolution,
        injection: &Injection,
        outputs: &[ControlSignal],
    ) -> Result<Self> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("frequency response: {m}")));
        c.validate()?;
        let w = &steady.waveforms;
        w.require_all(c, "frequency response")?;
        let known = |n: &NodeId| n.0 <= c.node_count();
        let mut combinations = Vec::with_capacity(outputs.len());
        for o in outputs {
            combinations.push(Output(match o {
                ControlSignal::Voltage { a, b } => {
                    if !(known(a) && known(b)) {
                        return bad(format!("unknown node {}", a.0.max(b.0)));
                    }
                    let volt = |n: &NodeId, s: f64| n.0.checked_sub(1).map(|k| (k, s));
                    volt(a, 1.0).into_iter().chain(volt(b, -1.0)).collect()
                }
                ControlSignal::Current { element } => {
                    let Some(j) = c.elements.iter().position(|e| e.name == *element) else {
                        return bad(format!("unknown element {element}"));
                    };
                    vec![(c.node_count() + j, 1.0)]
                }
                ControlSignal::JunctionTemperature { .. } => {
                    return bad("a junction temperature is no output".into())
                }
            }));
        }
        if outputs.is_empty() {
            return bad("no output".into());
        }

        // The circuit with the injected source.
        let mut circuit = c.clone();
        let input = match injection {
            Injection::Source { element } => {
                let j = c.elements.iter().position(|e| {
                    let source = matches!(
                        e.kind,
                        ElementKind::VoltageSource(_) | ElementKind::CurrentSource(_)
                    );
                    source && e.name == *element
                });
                let Some(j) = j else {
                    return bad(format!("no source called {element}"));
                };
                Some(j)
            }
            Injection::Current { from, into } => {
                if !(known(from) && known(into)) || from == into {
                    return bad("the current needs two different nodes of the circuit".into());
                }
                let mut name = String::from("injected current");
                while c.elements.iter().any(|e| e.name == name) {
                    name.push('_');
                }
                circuit.current_source(&name, *from, *into, Waveform::Dc { value: 0.0 });
                Some(c.elements.len())
            }
            _ => None,
        };

        let mut pieces: Vec<PieceEquations> = Vec::new();
        let mut keys: Vec<Piece> = Vec::new();
        let mut parts = Vec::new();
        let states = w.state_elements.len();
        let segments = segments(c, w, MAX_RESPONSE_SEGMENTS)?;
        for s in &segments {
            let piece = match keys.iter().position(|k| *k == s.piece) {
                Some(k) => k,
                None => {
                    let mut on = s.piece.0.clone();
                    on.resize(circuit.elements.len(), false);
                    pieces.push(circuit.piece_equations(&on, &s.piece.1, w.abs_tol, input)?);
                    keys.push(s.piece.clone());
                    keys.len() - 1
                }
            };
            let a = Matrix {
                n: states,
                a: pieces[piece].a.clone(),
            };
            parts.push(Part {
                piece,
                dt: s.dt,
                phi: if states > 0 { a.exp(s.dt)? } else { a },
                start: None,
                end: None,
                steady: None,
            });
        }
        let changes = Changes::new(c, steady, injection, &combinations)?;
        let rates = changes.find(&segments, &pieces, &mut parts)?;
        let integrated = matches!(injection, Injection::Frequency { .. });
        let mut common = 0.0;
        if integrated && !changes.varying {
            let gate = changes.gates.first().and_then(|&j| c.elements[j].gate());
            common = gate.map_or(0.0, Pwm::period);
            for (part, rates) in parts.iter_mut().zip(rates) {
                let p = &pieces[part.piece];
                part.steady = Some(Rates::new(p, &part.phi, &rates, part.dt)?);
            }
        }
        let around = around(&parts, states);
        Ok(Self {
            n: states,
            period: steady.period,
            pieces,
            parts,
            around,
            outputs: combinations,
            integrated,
            common,
        })
    }

    /// The outputs per unit of the signal at the frequency `f` (Hz).
    fn at(&self, f: f64) -> Result<Vec<Complex>> {
        let n = self.n;
        let jw = Complex::new(0.0, std::f64::consts::TAU * f);
        // Per piece b̂ = b_u + jω·b_du and x̂ = (jω − A)⁻¹·b̂.
        let mut rest: Vec<Vec<Complex>> = Vec::with_capacity(self.pieces.len());
        for p in &self.pieces {
            let mut x: Vec<Complex> = vec![Complex::ZERO; n];
            for (x, b) in x.iter_mut().zip(&p.b) {
                *x = real(b.0) + jw * b.1;
            }
            if !p.b.is_empty() && n > 0 {
                let mut m = self.resolvent(p, jw);
                solve_complex(&mut m, &mut x, n, 1)?;
            }
            rest.push(x);
        }
        // (1 − e^(−jωt))/(jω)
        let decay = |t: f64| {
            let half = 0.5 * jw.im * t;
            cis(-half) * (half.sin() * 2.0 / jw.im)
        };
        // Shift δt of a change, times e^(−jωt), less the common one.
        let shift = |s: &Start, w: &[Complex]| match &s.cause {
            Cause::Fixed => real(self.common) / jw,
            Cause::Signal { period, lag } if self.integrated => {
                // −(T·e^(−jω·lag) − T_common)/(jω)
                decay(*lag) * *period - real(period - self.common) / jw
            }
            Cause::Signal { period, lag } => cis(-jw.im * lag) * *period,
            Cause::State { x, u } => {
                let own = real(u.0) + jw * u.1;
                x.iter().zip(w).fold(own, |s, (x, w)| s + *w * *x)
            }
        };
        // w after the changes before the part, with the shift of the change that has not ended.
        let enter = |part: &Part, w: &mut [Complex], dt: &mut Complex| {
            if let Some(s) = &part.start {
                *dt = shift(s, w);
                for (w, f) in w.iter_mut().zip(&s.f) {
                    *w = *w + *dt * *f;
                }
            }
            if let Some(e) = &part.end {
                for (w, f) in w.iter_mut().zip(&e.f) {
                    *w = *w - *dt * *f;
                }
            }
        };
        let turn = |part: &Part| cis(-jw.im * part.dt);
        // w at the end of the part from that after its start; also e^(A·dt)·e^(−jω·dt)·(w − x̂).
        let through = |part: &Part, w: &[Complex]| -> (Vec<Complex>, Vec<Complex>) {
            let x = &rest[part.piece];
            let away: Vec<Complex> = w.iter().zip(x).map(|(w, x)| *w - *x).collect();
            let turn = turn(part);
            let free: Vec<Complex> = part
                .phi
                .a
                .chunks_exact(n.max(1))
                .map(|row| {
                    let sum = (row.iter().zip(&away)).fold(Complex::ZERO, |s, (p, a)| s + *a * *p);
                    turn * sum
                })
                .collect();
            let mut end: Vec<Complex> = free.iter().zip(x).map(|(e, x)| *e + *x).collect();
            if let Some(s) = &part.steady {
                // −T·∫e^((A − jω)(Δt − t))·e^(A·t)·Ẋ(0)·dt
                let by = decay(part.dt) * -self.common;
                end.iter_mut()
                    .zip(&s.end)
                    .for_each(|(e, x)| *e = *e + by * *x);
            }
            (end, free)
        };

        // w(T) for w(0) = 0; self.around is the matrix of w(T) − w(T; 0) over w(0), without e^(−jωT).
        let mut g = vec![Complex::ZERO; n];
        let mut dt = Complex::ZERO;
        for part in &self.parts {
            enter(part, &mut g, &mut dt);
            g = through(part, &g).0;
            dt = dt * turn(part);
        }
        let around = cis(-jw.im * self.period);
        let mut a: Vec<Complex> = self.around.a.iter().map(|v| -(around * *v)).collect();
        for k in 0..n {
            a[k * n + k] = a[k * n + k] + Complex::ONE;
        }
        solve_complex(&mut a, &mut g, n, 1)?;

        // The component at ω of the outputs.
        let mut w = g;
        let mut y = vec![Complex::ZERO; self.outputs.len()];
        // Integral of w over each piece, as (A − jω)⁻¹ of a sum, and what the source adds.
        let mut sums = vec![vec![Complex::ZERO; n]; self.pieces.len()];
        let mut time = vec![0.0; self.pieces.len()];
        for part in &self.parts {
            enter(part, &mut w, &mut dt);
            if let Some(e) = &part.end {
                for (y, jump) in y.iter_mut().zip(&e.y) {
                    *y = *y + dt * *jump;
                }
            }
            let (end, free) = through(part, &w);
            let x = &rest[part.piece];
            for (((s, e), w), x) in sums[part.piece].iter_mut().zip(&free).zip(&w).zip(x) {
                *s = *s + (*w - *x) - *e;
            }
            if let Some(r) = &part.steady {
                // The integral over dv/dt = (A − jω)·v − T·Ẋ from v = 0.
                let decay = decay(part.dt);
                for (k, s) in sums[part.piece].iter_mut().enumerate() {
                    *s = *s + (decay * r.end[k] - real(r.rise[k])) * self.common;
                }
            }
            time[part.piece] += part.dt;
            w = end;
            dt = dt * turn(part);
        }
        let pieces = self.pieces.iter().zip(sums).zip(time).zip(&rest);
        for (((p, mut s), t), x) in pieces {
            if n > 0 {
                let mut m = self.resolvent(p, jw);
                solve_complex(&mut m, &mut s, n, 1)?;
            }
            // ∫w dt over the time in this piece.
            for (s, x) in s.iter_mut().zip(x) {
                *s = *s + *x * t;
            }
            for (y, o) in y.iter_mut().zip(&self.outputs) {
                for (s, column) in s.iter().zip(&p.c) {
                    *y = *y + *s * o.of(column);
                }
                for &(k, sign) in &o.0 {
                    if let Some(d) = p.d.get(k) {
                        *y = *y + (real(d.0) + jw * d.1) * (sign * t);
                    }
                }
            }
        }
        for y in &mut y {
            *y = *y * (1.0 / self.period);
            if !y.is_finite() {
                return Err(Error::NonFinite(format!("frequency response at {f} Hz")));
            }
        }
        Ok(y)
    }

    /// jω − A (row-major).
    fn resolvent(&self, p: &PieceEquations, jw: Complex) -> Vec<Complex> {
        let mut m: Vec<Complex> = p.a.iter().map(|a| real(-a)).collect();
        for k in 0..self.n {
            m[k * self.n + k] = m[k * self.n + k] + jw;
        }
        m
    }
}

/// The matrix of the state after all `parts` over the one before them.
fn around(parts: &[Part], n: usize) -> Matrix {
    let mut m = Matrix::identity(n);
    // Row of δt over the state at the start of the period.
    let mut dt = vec![0.0; n];
    let add = |m: &mut Matrix, f: &[f64], dt: &[f64], sign: f64| {
        for (row, f) in m.a.chunks_exact_mut(n.max(1)).zip(f) {
            row.iter_mut().zip(dt).for_each(|(m, d)| *m += sign * f * d);
        }
    };
    for part in parts {
        if let Some(s) = &part.start {
            dt.fill(0.0);
            if let Cause::State { x, .. } = &s.cause {
                for (row, x) in m.a.chunks_exact(n.max(1)).zip(x) {
                    dt.iter_mut().zip(row).for_each(|(d, m)| *d += x * m);
                }
            }
            add(&mut m, &s.f, &dt, 1.0);
        }
        if let Some(e) = &part.end {
            add(&mut m, &e.f, &dt, -1.0);
        }
        m = part.phi.times(&m);
    }
    m
}

/// Values z (as in [`PieceEquations`]) and dx/dt at one side of an instant.
type Side = (Vec<f64>, Vec<f64>);

/// The gate edge at which an element changes.
struct Edge {
    /// The signal moves it.
    moves: bool,
    /// Period of the gate signal and time from reading the signal to the edge (s).
    period: f64,
    lag: f64,
}

/// Finds the changes of the circuit and what moves them.
struct Changes<'a> {
    c: &'a Circuit,
    steady: &'a PeriodicSolution,
    outputs: &'a [Output],
    /// Elements whose gate signals the signal moves, and when the modulator reads it.
    gates: Vec<usize>,
    sampling: PwmSampling,
    only_duty: bool,
    /// Some source is not constant.
    varying: bool,
}

impl<'a> Changes<'a> {
    fn new(
        c: &'a Circuit,
        steady: &'a PeriodicSolution,
        injection: &Injection,
        outputs: &'a [Output],
    ) -> Result<Self> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("frequency response: {m}")));
        let mut gates = Vec::new();
        let mut sampling = PwmSampling::Natural;
        if let Some((names, s)) = injection.gates() {
            sampling = s;
            for name in names {
                let j = c.elements.iter().position(|e| e.name == *name);
                match j.filter(|&j| c.elements[j].gate().is_some()) {
                    Some(j) => gates.push(j),
                    None => return bad(format!("{name} is no element with a gate signal")),
                }
            }
            if gates.is_empty() {
                return bad("no gate for the signal".into());
            }
        }
        let varying = c.elements.iter().any(|e| match &e.kind {
            ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
                !matches!(w, Waveform::Dc { .. })
            }
            _ => false,
        });
        Ok(Self {
            c,
            steady,
            outputs,
            gates,
            sampling,
            only_duty: matches!(injection, Injection::Duty { .. }),
            varying,
        })
    }

    /// The edge of the gate signal of the element `j` at `t` (s) that turns it `on` or off; `None` if there
    /// is none.
    fn edge(&self, j: usize, on: bool, t: f64) -> Option<Edge> {
        let pwm: &Pwm = self.c.elements[j].gate()?;
        let period = pwm.period();
        let t_0 = pwm.phase * period;
        let k = ((t - t_0) / period + EDGE_TOL).floor();
        let t_p = t_0 + k * period;
        let rel = t - t_p;
        let (at_on, at_off) = pwm.offsets(t_p);
        let at = if on { at_on } else { at_off };
        if (rel - at).abs() > EDGE_TOL * period {
            return None;
        }
        // The duty cycle sets the end of the high time.
        let moves = !self.only_duty || on == pwm.complementary;
        Some(Edge {
            moves: self.gates.contains(&j) && moves,
            period,
            lag: match self.sampling {
                // The dead time runs from the instant at which the modulator switches.
                PwmSampling::Natural if on => pwm.t_dead,
                PwmSampling::Natural => 0.0,
                PwmSampling::PeriodStart => rel.max(0.0),
            },
        })
    }

    /// The solutions before and after the boundary between the parts `a` and `b`, which is at `t` (s).
    fn sides(&self, a: &Segment, b: &Segment, t: f64) -> Result<(Side, Side)> {
        let w = &self.steady.waveforms;
        if a.crossing.is_some() {
            // Between two points of the waveforms.
            let x = self.states(&|wave| w.value_at(wave, t));
            let side = |s: &Segment| self.c.solution(t, &x, &s.piece.0, &s.piece.1, w.abs_tol);
            return Ok((side(a)?, side(b)?));
        }
        // The first and the last point at this time: before and after everything that switches. The
        // period starts after its end.
        let (first, last) = if t == w.times[0] {
            let end = w.times[w.times.len() - 1];
            (
                w.times.partition_point(|&x| x < end),
                w.times.partition_point(|&x| x <= t) - 1,
            )
        } else {
            (
                w.times.partition_point(|&x| x < t),
                w.times.partition_point(|&x| x <= t) - 1,
            )
        };
        Ok((self.c.point(w, first), self.c.point(w, last)))
    }

    /// The states, with `read` for the value of a waveform.
    fn states(&self, read: &dyn Fn(&[f64]) -> f64) -> Vec<f64> {
        let w = &self.steady.waveforms;
        let of = |&j: &usize| {
            if self.c.elements[j].kind.is_capacitor() {
                read(&w.element_voltage(self.c, j))
            } else {
                read(&w.element_currents[j])
            }
        };
        w.state_elements.iter().map(of).collect()
    }

    /// Writes the changes at the boundaries of the `segments` into their `parts`. Returns the derivative
    /// dx/dt of the steady state at the start of each part.
    fn find(
        &self,
        segments: &[Segment],
        pieces: &[PieceEquations],
        parts: &mut [Part],
    ) -> Result<Vec<Vec<f64>>> {
        let n = segments.len();
        let mut rates = Vec::with_capacity(n);
        let near = CHAIN * self.steady.period;
        // Time of the last boundary and z₋ of the change that it belongs to.
        let mut open: Option<(f64, Vec<f64>)> = None;
        let mut last_end: Option<usize> = None;
        for i in 0..n {
            let (a, b) = (&segments[(i + n - 1) % n], &segments[i]);
            let t = b.t;
            if a.piece == b.piece {
                // Only at the start of the period.
                rates.push(self.sides(a, b, t)?.1 .1);
                continue;
            }
            let flips: Vec<(usize, bool)> = (a.piece.0.iter().zip(&b.piece.0).enumerate())
                .filter(|(_, (a, b))| a != b)
                .map(|(j, (_, &on))| (j, on))
                .collect();
            let edges: Vec<(usize, Edge)> = flips
                .iter()
                .filter_map(|&(j, on)| Some((j, self.edge(j, on, t)?)))
                .collect();
            let (before, after) = self.sides(a, b, t)?;
            let chain = open.take().filter(|o| edges.is_empty() && t - o.0 <= near);
            let z = match chain {
                Some((_, z)) => {
                    // Part of the change before.
                    if let Some(k) = last_end {
                        parts[k].end = None;
                    }
                    z
                }
                None => {
                    let cause = match self.gate_cause(&edges, t)? {
                        Some(cause) => cause,
                        None => {
                            let q = &pieces[parts[(i + n - 1) % n].piece];
                            self.state_cause(a, q, &flips, &before, t)?
                        }
                    };
                    parts[i].start = Some(Start { cause, f: before.1 });
                    before.0
                }
            };
            rates.push(after.1.clone());
            parts[i].end = Some(End {
                f: after.1,
                y: (self.outputs.iter())
                    .map(|o| o.of(&z) - o.of(&after.0))
                    .collect(),
            });
            last_end = Some(i);
            open = Some((t, z));
        }
        Ok(rates)
    }

    /// What moves a change with the gate `edges` at `t` (s); `None` without one.
    fn gate_cause(&self, edges: &[(usize, Edge)], t: f64) -> Result<Option<Cause>> {
        let Some(moved) = edges.iter().find(|e| e.1.moves) else {
            return Ok((!edges.is_empty()).then_some(Cause::Fixed));
        };
        if let Some(fixed) = edges.iter().find(|e| !e.1.moves) {
            return Err(Error::InvalidParameter(format!(
                "frequency response: {} switches at the same instant ({t} s) as a gate signal that moves, but does \
                 not move with it: add it to the gates of the signal, or choose an operating point where \
                 the edges do not coincide",
                self.c.elements[fixed.0].name
            )));
        }
        Ok(Some(Cause::Signal {
            period: moved.1.period,
            lag: moved.1.lag,
        }))
    }

    /// How the state moves a change at `t` (s) after the part `a` with the equations `q`.
    fn state_cause(
        &self,
        a: &Segment,
        q: &PieceEquations,
        flips: &[(usize, bool)],
        before: &Side,
        t: f64,
    ) -> Result<Cause> {
        let (z, f) = before;
        if let Some(x) = &a.crossing {
            // The state itself reaches the corner.
            let mut row = vec![0.0; f.len()];
            row[x.state] = -1.0 / f[x.state];
            if !row[x.state].is_finite() {
                return Err(self.unclear(t));
            }
            return Ok(Cause::State {
                x: row,
                u: (0.0, 0.0),
            });
        }
        // The solution a moment earlier with the same states, for the effect of varying sources.
        let h = 1e-7 * self.steady.period;
        let w = &self.steady.waveforms;
        let earlier = if self.varying {
            let k = w.times.partition_point(|&x| x < t).min(w.times.len() - 1);
            let x = self.states(&|wave| wave[k]);
            let at = |t| self.c.solution(t, &x, &a.piece.0, &a.piece.1, w.abs_tol);
            Some((at(t - 0.5 * h)?.0, at(t - 1.5 * h)?.0))
        } else {
            None
        };
        // Per device its distance from the limit in time (s), and δt.
        let mut found: Vec<(f64, Vec<f64>, (f64, f64))> = Vec::new();
        for &(j, on) in flips {
            let e = &self.c.elements[j];
            let v_0 = match e.kind {
                ElementKind::Diode { v_f0, .. } => v_f0,
                ElementKind::Igbt { v_ce0, .. } => v_ce0,
                ElementKind::Thyristor { v_t0, .. } => v_t0,
                _ => continue,
            };
            // Current of a conducting, forward voltage of a blocking device.
            let nodes = self.c.node_count();
            let volt = |z: &dyn Fn(usize) -> f64, n: NodeId| n.0.checked_sub(1).map_or(0.0, z);
            let read = |z: &dyn Fn(usize) -> f64| {
                if on {
                    volt(z, e.a) - volt(z, e.b)
                } else {
                    z(nodes + j)
                }
            };
            let g = read(&|k| z[k]) - if on { v_0 } else { 0.0 };
            let x: Vec<f64> = q.c.iter().map(|column| read(&|k| column[k])).collect();
            let mut rate: f64 = x.iter().zip(f).map(|(x, f)| x * f).sum();
            if let Some((late, early)) = &earlier {
                rate += (read(&|k| late[k]) - read(&|k| early[k])) / h;
            }
            let u = if q.d.is_empty() {
                (0.0, 0.0)
            } else {
                (read(&|k| q.d[k].0), read(&|k| q.d[k].1))
            };
            let distance = (g / rate).abs();
            if distance.is_finite() {
                found.push((
                    distance,
                    x.iter().map(|x| -x / rate).collect(),
                    (-u.0 / rate, -u.1 / rate),
                ));
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        let first = found
            .first()
            .filter(|f| f.0 <= AT_LIMIT * self.steady.period);
        let Some((distance, x, u)) = first else {
            return Err(self.unclear(t));
        };
        // Others that are at their limit, too, must give the same shift.
        let span = |wave: &[f64]| {
            let (lo, hi) =
                (wave.iter()).fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
            hi - lo
        };
        let sizes = self.states(&span);
        for other in &found[1..] {
            if other.0 > distance + 1e-9 * self.steady.period {
                break;
            }
            let apart = (x.iter().zip(&other.1).zip(&sizes))
                .map(|((a, b), s)| (a - b).abs() * s)
                .fold(0.0, f64::max);
            if apart > SAME_SHIFT * self.steady.period {
                return Err(Error::Unsupported(format!(
                    "frequency response: two devices reach their limits at the same instant ({t} s) \
                     independently of each other"
                )));
            }
        }
        Ok(Cause::State {
            x: x.clone(),
            u: *u,
        })
    }

    fn unclear(&self, t: f64) -> Error {
        Error::Unsupported(format!(
            "frequency response: nothing reaches its limit where the circuit changes at t = {t} s; a finer \
             steady state (h_max, rel_tol) may help"
        ))
    }
}

/// Response of the `outputs` (V or A) to a small sine at `injection`, per unit of it, at the frequencies
/// `f` in Hz (finite, > 0), around the periodic steady state `steady` of `c` ([module docs](self)). The
/// steady state has to be that of the same circuit with all waveforms, from
/// [`super::periodic_steady_state`].
///
/// Errors: [`Error::InvalidParameter`] for an unknown source, gate, node or element, a junction temperature
/// as output, a frequency out of range, more than [`MAX_AC_POINTS`] frequencies, or gate edges
/// that coincide with others that do not move; [`Error::Unsupported`] for more than
/// [`MAX_RESPONSE_SEGMENTS`] switch states in the period and where the cause of a change is not
/// clear (module docs); [`Error::SingularMatrix`] at a resonance
/// without damping, or at a multiple of 1/T for a state that nothing damps; [`Error::NonFinite`].
pub fn frequency_response(
    c: &Circuit,
    steady: &PeriodicSolution,
    injection: &Injection,
    outputs: &[ControlSignal],
    f: &[f64],
) -> Result<FrequencyResponse> {
    if f.len() > MAX_AC_POINTS || f.iter().any(|f| !(f.is_finite() && *f > 0.0)) {
        return Err(Error::InvalidParameter(format!(
            "frequency response: at most {MAX_AC_POINTS} frequencies, each finite and > 0 Hz"
        )));
    }
    let response = Response::new(c, steady, injection, outputs)?;
    let mut out = vec![Vec::with_capacity(f.len()); outputs.len()];
    for &f in f {
        for (o, y) in out.iter_mut().zip(response.at(f)?) {
            o.push(y);
        }
    }
    Ok(FrequencyResponse {
        f: f.to_vec(),
        outputs: out,
    })
}

/// Input impedance in Ω at the voltage source `source` of `c` at the frequencies `f` (Hz): its voltage by
/// the current that it delivers, around the steady state. At low frequencies a regulated
/// converter would show a negative resistance; here the gate signals do not react.
///
/// Errors: those of [`frequency_response`]; [`Error::InvalidParameter`] if `source` is not a voltage
/// source.
pub fn input_impedance(
    c: &Circuit,
    steady: &PeriodicSolution,
    source: &str,
    f: &[f64],
) -> Result<Vec<Complex>> {
    let element = c.elements.iter().find(|e| e.name == source);
    if !element.is_some_and(|e| matches!(e.kind, ElementKind::VoltageSource(_))) {
        return Err(Error::InvalidParameter(format!(
            "input impedance: {source} is no voltage source"
        )));
    }
    let injection = Injection::Source {
        element: source.into(),
    };
    let current = ControlSignal::Current {
        element: source.into(),
    };
    let r = frequency_response(c, steady, &injection, &[current], f)?;
    // The current of the source counts from its positive to its negative terminal, through it.
    Ok(r.outputs[0].iter().map(|y| -y.recip()).collect())
}

/// Output impedance in Ω between the nodes `p` and `n` of `c` at the frequencies `f` (Hz): the voltage
/// that a small current into `p` and out of `n` causes, with everything that is connected there, also
/// the load. The gate signals do not react.
///
/// Errors: those of [`frequency_response`].
pub fn output_impedance(
    c: &Circuit,
    steady: &PeriodicSolution,
    p: NodeId,
    n: NodeId,
    f: &[f64],
) -> Result<Vec<Complex>> {
    let injection = Injection::Current { from: n, into: p };
    let voltage = ControlSignal::Voltage { a: p, b: n };
    let mut r = frequency_response(c, steady, &injection, &[voltage], f)?;
    Ok(r.outputs.swap_remove(0))
}
