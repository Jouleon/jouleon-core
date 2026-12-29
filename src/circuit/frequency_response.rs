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
//! exactly. A duty cycle, a phase shift or a frequency moves switching instants. An instant that comes
//! later by δt extends the time of the old switch states, with the derivatives dx/dt before (f₋) and
//! after (f₊) the instant in the steady state:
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
//! The instants at which a diode or thyristor turns off move with the state, but both switch states have the same
//! dx/dt there, so they need no correction.
//!
//! # Limits
//!
//! - Small signals: the result is the linearisation at the steady state. Near the boundary between
//!   continuous and discontinuous current the linear range is small.
//! - The response at f says nothing about the components at n/T ± f that a sine also causes. At a multiple
//!   of 1/(2·T) these fall together with f, and the measured value would depend on the phase of the sine.
//! - The phase of a frequency signal is its integral. Towards 0 Hz the rounding of the steady state, which
//!   a common time shift of all edges should not see, is divided by ω, too: with a tolerance of 1e-9
//!   the imaginary part is unreliable below some 10 Hz.
//! - A gate edge that another gate signal shares, which the signal does not move, has no
//!   linearisation: the result would depend on the direction of the shift. That is an error.

use serde::{Deserialize, Serialize};

use super::ac::{Complex, MAX_AC_POINTS};
use super::monodromy::{segments, Matrix, Piece};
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

/// A switching instant that the signal moves.
struct Moved {
    /// f₋ − f₊ per state.
    x: Vec<f64>,
    /// y₋ − y₊ per output.
    y: Vec<f64>,
    /// Period of the gate signal (s): δt per unit of a duty cycle or phase shift.
    period: f64,
    /// Time from the instant at which the modulator reads the signal to the edge (s).
    lag: f64,
}

/// A part of the period with constant switch states.
struct Part {
    /// Index in [`Response::pieces`].
    piece: usize,
    dt: f64,
    /// e^(A·dt).
    phi: Matrix,
    /// (state, factor) of a corner of a non-linear characteristic at the end.
    ratio: Option<(usize, f64)>,
    /// Moved instants at the start.
    moved: Vec<Moved>,
}

/// The linearised period of a circuit.
struct Response {
    n: usize,
    period: f64,
    pieces: Vec<PieceEquations>,
    parts: Vec<Part>,
    outputs: Vec<Output>,
    /// The signal is a frequency: the edges move with its integral.
    integrated: bool,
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
        let mut moves = match injection.gates() {
            Some(_) => moved_instants(c, steady, injection, &combinations)?,
            None => Vec::new(),
        };
        let states = w.state_elements.len();
        for s in segments(c, w, MAX_RESPONSE_SEGMENTS)? {
            let piece = match keys.iter().position(|k| *k == s.piece) {
                Some(k) => k,
                None => {
                    let mut on = s.piece.0.clone();
                    on.resize(circuit.elements.len(), false);
                    pieces.push(circuit.piece_equations(&on, &s.piece.1, w.abs_tol, input)?);
                    keys.push(s.piece);
                    keys.len() - 1
                }
            };
            let a = Matrix {
                n: states,
                a: pieces[piece].a.clone(),
            };
            // The instants up to the start of this part.
            let now = moves.partition_point(|m| m.0 <= s.t);
            parts.push(Part {
                piece,
                dt: s.dt,
                phi: if states > 0 { a.exp(s.dt)? } else { a },
                ratio: s.crossing.map(|x| (x.state, x.ratio)),
                moved: moves.drain(..now).map(|m| m.1).collect(),
            });
        }
        // An instant at the very end of the record.
        if let (false, Some(piece)) = (moves.is_empty(), parts.last().map(|p| p.piece)) {
            parts.push(Part {
                piece,
                dt: 0.0,
                phi: Matrix::identity(states),
                ratio: None,
                moved: moves.into_iter().map(|m| m.1).collect(),
            });
        }
        Ok(Self {
            n: states,
            period: steady.period,
            pieces,
            parts,
            outputs: combinations,
            integrated: matches!(injection, Injection::Frequency { .. }),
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
        // Shift of a moved instant, times e^(−jωt).
        let shift = |m: &Moved| {
            let lag = cis(-jw.im * m.lag) * m.period;
            if self.integrated {
                -(lag / jw)
            } else {
                lag
            }
        };
        // w after the shifted instants at the start of the part.
        let enter = |part: &Part, w: &mut [Complex]| {
            for m in &part.moved {
                let dt = shift(m);
                for (w, x) in w.iter_mut().zip(&m.x) {
                    *w = *w + dt * *x;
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
            if let Some((k, r)) = part.ratio {
                end[k] = end[k] * r;
            }
            (end, free)
        };

        // w(T) for w(0) = 0, and the matrix of w(T) − w(T; 0) over w(0).
        let mut g = vec![Complex::ZERO; n];
        let mut m = Matrix::identity(n);
        for part in &self.parts {
            enter(part, &mut g);
            g = through(part, &g).0;
            m = part.phi.times(&m);
            if let Some((k, r)) = part.ratio {
                m.a[k * n..(k + 1) * n].iter_mut().for_each(|v| *v *= r);
            }
        }
        let around = cis(-jw.im * self.period);
        let mut a: Vec<Complex> = m.a.iter().map(|v| -(around * *v)).collect();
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
            enter(part, &mut w);
            for m in &part.moved {
                let dt = shift(m);
                for (y, jump) in y.iter_mut().zip(&m.y) {
                    *y = *y + dt * *jump;
                }
            }
            let (end, free) = through(part, &w);
            let x = &rest[part.piece];
            for (((s, e), w), x) in sums[part.piece].iter_mut().zip(&free).zip(&w).zip(x) {
                *s = *s + (*w - *x) - *e;
            }
            time[part.piece] += part.dt;
            w = end;
        }
        for (((p, mut s), t), x) in self.pieces.iter().zip(sums).zip(time).zip(&rest) {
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

/// The switching instants (s) that a signal at the gates of `injection` moves, in time order.
fn moved_instants(
    c: &Circuit,
    steady: &PeriodicSolution,
    injection: &Injection,
    outputs: &[Output],
) -> Result<Vec<(f64, Moved)>> {
    let bad = |m: String| Err(Error::InvalidParameter(format!("frequency response: {m}")));
    let Some((names, sampling)) = injection.gates() else {
        return Ok(Vec::new());
    };
    let mut gates: Vec<(usize, &Pwm)> = Vec::new();
    for name in names {
        let j = c.elements.iter().position(|e| e.name == *name);
        match j.and_then(|j| Some((j, c.elements[j].gate()?))) {
            Some(g) => gates.push(g),
            None => return bad(format!("{name} is no element with a gate signal")),
        }
    }
    if gates.is_empty() {
        return bad("no gate for the signal".into());
    }
    let only_duty = matches!(injection, Injection::Duty { .. });
    // Whether the signal moves the event of the element `j` at `t`, with the time (s) since the start of
    // the period of its gate signal; `None` for an event that is not at an edge of the gate signal.
    let edge = |j: usize, on: bool, t: f64| -> Option<(bool, f64, f64)> {
        let pwm = c.elements[j].gate()?;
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
        let listed = gates.iter().any(|g| g.0 == j);
        // The duty cycle sets the end of the high time.
        let moves = !only_duty || on == pwm.complementary;
        Some((listed && moves, rel.max(0.0), period))
    };
    let w = &steady.waveforms;
    let mut out: Vec<(f64, Moved)> = Vec::new();
    let mut k = 0;
    while k < w.events.len() {
        let t = w.events[k].t;
        let same = w.events[k..].iter().take_while(|e| e.t == t).count();
        let mut moved: Option<(f64, f64)> = None;
        let mut fixed = None;
        for e in &w.events[k..k + same] {
            match edge(e.element, e.on, t) {
                Some((true, rel, period)) => moved = Some((rel, period)),
                Some((false, ..)) => fixed = Some(e.element),
                None => {}
            }
        }
        k += same;
        let Some((rel, period)) = moved else {
            continue;
        };
        if let Some(j) = fixed {
            return bad(format!(
                "{} switches at the same instant ({t} s) as a gate signal that moves, but does not move with \
                 it: add it to the gates of the signal, or choose an operating point where the edges \
                 do not coincide",
                c.elements[j].name
            ));
        }
        // The first and the last point at this time: before and after everything that switches.
        let first = w.times.partition_point(|&x| x < t);
        let last = w.times.partition_point(|&x| x <= t);
        if last < first + 2 {
            return bad(format!(
                "the waveforms have no two points at the event at {t} s"
            ));
        }
        let (z0, f0) = c.point(w, first);
        let (z1, f1) = c.point(w, last - 1);
        out.push((
            t,
            Moved {
                x: f0.iter().zip(&f1).map(|(a, b)| a - b).collect(),
                y: outputs.iter().map(|o| o.of(&z0) - o.of(&z1)).collect(),
                period,
                lag: match sampling {
                    PwmSampling::Natural => 0.0,
                    PwmSampling::PeriodStart => rel,
                },
            },
        ));
    }
    Ok(out)
}

/// Response of the `outputs` (V or A) to a small sine at `injection`, per unit of it, at the frequencies
/// `f` in Hz (finite, > 0), around the periodic steady state `steady` of `c` ([module docs](self)). The
/// steady state has to be that of the same circuit with all waveforms, from
/// [`super::periodic_steady_state`].
///
/// Errors: [`Error::InvalidParameter`] for an unknown source, gate, node or element, a junction temperature
/// as output, a frequency out of range, more than [`MAX_AC_POINTS`] frequencies, or gate edges
/// that coincide with others that do not move; [`Error::Unsupported`] for more than
/// [`MAX_RESPONSE_SEGMENTS`] switch states in the period; [`Error::SingularMatrix`] at a resonance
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
