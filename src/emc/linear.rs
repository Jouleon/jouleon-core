//! The linear part of a switched circuit in the frequency domain, driven by the calculated waveforms
//! of its devices.
//!
//! A filter with parasitics oscillates below and far above the switching frequency with a high
//! quality factor. After the change from ideal to real switches these oscillations need many periods
//! to decay, although the devices repeat after a few, and at 100 dB below the DC link the round-off of
//! a time integration shows. So the spectrum behind the filter does not come from the calculated
//! voltage at the artificial network.
//!
//! By the substitution theorem a two-terminal part can be replaced by a source with its waveform (C.
//! A. Desoer, E. S. Kuh, *Basic Circuit Theory*, 1969, ch. 16). Every device with the voltage v and
//! the current i becomes a resistor R in series with a source
//!
//! ```text
//! e(t) = v(t) − R·i(t)
//! ```
//!
//! which satisfies the same v and i for any R. A voltage or a current source alone would make a loop
//! with the DC link capacitor or a cut set with the inductances of the leads, where small errors of
//! the waveforms cause large currents or voltages. R is the ratio of the peak-to-peak values of v and
//! i, so that both count alike. What remains is linear with periodic sources: one AC analysis per
//! harmonic gives its exact periodic steady state.

use super::harmonics;
use crate::circuit::ac::Complex;
use crate::circuit::{Circuit, Element, ElementKind, NodeId, Waveform};
use crate::{Error, Result};

/// Range of a waveform.
#[derive(Clone, Copy)]
pub(super) struct Span(f64, f64);

impl Default for Span {
    fn default() -> Self {
        Self(f64::MAX, f64::MIN)
    }
}

impl Span {
    pub fn add(&mut self, y: f64) {
        *self = Self(self.0.min(y), self.1.max(y));
    }

    /// Peak-to-peak value, negative without a value.
    pub fn size(self) -> f64 {
        self.1 - self.0
    }
}

/// Resistance in Ω in series with the source that stands for a device, from the peak-to-peak values of
/// its voltage in V and its current in A. Any value > 0 gives the same result, but for the rounding.
pub(super) fn device_resistance(v: f64, i: f64) -> f64 {
    if v > 0.0 && i > 0.0 {
        v / i
    } else {
        1.0
    }
}

/// Puts the resistance `r` (Ω) and a source of `mean` (V) in series between two nodes of `circuit`,
/// for the part number `k`. Returns the index of the source.
pub(super) fn add_source(
    circuit: &mut Circuit,
    k: usize,
    [a, b]: [NodeId; 2],
    r: f64,
    mean: f64,
) -> usize {
    let middle = circuit.add_node(&format!("port {k}"));
    let wave = Waveform::Dc { value: mean };
    circuit.elements.extend([
        Element {
            name: format!("port {k} r"),
            a,
            b: middle,
            kind: ElementKind::Resistor { r },
        },
        Element {
            name: format!("port {k} e"),
            a: middle,
            b,
            kind: ElementKind::VoltageSource(wave),
        },
    ]);
    circuit.elements.len() - 1
}

/// Waveforms of a two-terminal part over one period.
pub(super) struct Port {
    /// First terminal.
    pub a: NodeId,
    /// Second terminal.
    pub b: NodeId,
    /// Voltage v_a − v_b in V.
    pub v: Vec<f64>,
    /// Current from a through the part to b in A.
    pub i: Vec<f64>,
}

impl Port {
    /// The resistance in Ω and the source voltage in V that stand for the part.
    pub fn source(&self) -> (f64, Vec<f64>) {
        let span = |y: &[f64]| {
            let mut s = Span::default();
            y.iter().for_each(|y| s.add(*y));
            s.size()
        };
        let r = device_resistance(span(&self.v), span(&self.i));
        let e = self.v.iter().zip(&self.i).map(|(v, i)| v - r * i);
        (r, e.collect())
    }
}

/// The circuit without its devices in the periodic steady state.
pub(super) struct LinearPart {
    circuit: Circuit,
    f_0: f64,
    /// `voltages[j][k]`: phasor (peak) in V of `NodeId(j + 1)` at the harmonic k + 1.
    voltages: Vec<Vec<Complex>>,
    /// The same in A per element.
    currents: Vec<Vec<Complex>>,
    /// Direct current in A per element, 0 for elements that store no current. `None` if the
    /// circuit has no unique DC state: capacitors in series, or inductors without resistance in
    /// parallel, share the direct voltage or current by their history.
    direct: Option<Vec<f64>>,
}

impl LinearPart {
    /// The harmonics 1 to `n` of `circuit`, which holds no switch or diode, with the parts `ports`
    /// that belong between its nodes. `t` are the times of the waveforms in s over one period. The
    /// sources of `circuit` must be constant.
    pub fn new(mut circuit: Circuit, ports: &[Port], t: &[f64], n: usize) -> Result<Self> {
        let first = circuit.elements.len();
        let mut f_0 = 0.0;
        let mut drives = Vec::with_capacity(ports.len());
        for (k, p) in ports.iter().enumerate() {
            let (r, e) = p.source();
            let h = harmonics(t, &e, n)?;
            f_0 = h.f_0;
            add_source(&mut circuit, k, [p.a, p.b], r, h.mean);
            drives.push(h);
        }
        let f: Vec<f64> = (1..=n).map(|k| k as f64 * f_0).collect();
        let ac = circuit.solve_ac(&f, |j, k| {
            let port = j
                .checked_sub(first)
                .filter(|j| j % 2 == 1)
                .map(|j| &drives[j / 2]);
            port.map_or(Complex::ZERO, |h| {
                let (s, c) = h.phase[k].sin_cos();
                Complex::new(c, s) * (std::f64::consts::SQRT_2 * h.rms[k])
            })
        })?;
        let direct = match circuit.switching_dc_state(0.0, 1e-9) {
            Ok(state) => {
                let mut direct = vec![0.0; circuit.elements.len()];
                let states = circuit.elements.iter().enumerate();
                let states = states.filter(|(_, e)| e.is_state()).map(|(j, _)| j);
                for (j, x) in states.zip(state) {
                    if !matches!(circuit.elements[j].kind, ElementKind::Capacitor { .. }) {
                        direct[j] = x;
                    }
                }
                Some(direct)
            }
            Err(Error::SingularMatrix | Error::NoConvergence { .. }) => None,
            Err(e) => return Err(e),
        };
        Ok(Self {
            circuit,
            f_0,
            voltages: ac.node_voltages,
            currents: ac.element_currents,
            direct,
        })
    }

    /// Phasors (peak) in V of the voltage from `a` to `b` at the harmonics 1, 2, …
    pub fn voltage(&self, a: NodeId, b: NodeId) -> Vec<Complex> {
        let at = |n: NodeId, k: usize| {
            n.0.checked_sub(1)
                .map_or(Complex::ZERO, |j| self.voltages[j][k])
        };
        let n = self.currents.first().map_or(0, Vec::len);
        (0..n).map(|k| at(a, k) - at(b, k)).collect()
    }

    /// Current in A of the capacitor, inductor or winding `name` at the times `t` (s) from the start
    /// of the period; `None` if there is no such element. `mean` is its direct current in A, used
    /// if the circuit alone does not determine it.
    pub fn current(&self, name: &str, t: &[f64], mean: f64) -> Option<Vec<f64>> {
        let mut elements = self.circuit.elements.iter();
        let j = elements.position(|e| e.name == name && e.is_state())?;
        let w = 2.0 * std::f64::consts::PI * self.f_0;
        let direct = self.direct.as_ref().map_or(mean, |d| d[j]);
        Some(
            t.iter()
                .map(|t| {
                    // z^k by Horner's rule: Σ c_k·z^k with z = e^(jωt).
                    let (s, c) = (w * t).sin_cos();
                    let z = Complex::new(c, s);
                    let sum = self.currents[j]
                        .iter()
                        .rev()
                        .fold(Complex::ZERO, |sum, i| (sum + *i) * z);
                    direct + sum.re
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part with a square wave of ±V feeds R and L in series, so that the current is
    /// i(t) = V/R·(1 − 2·e^(−t/τ)/(1 + e^(−T/2τ))) in the first half of the period.
    #[test]
    fn square_wave_on_r_and_l_in_closed_form() {
        let (v, r, l, period) = (10.0, 2.0, 5e-6, 10e-6);
        let tau = l / r;
        let half =
            |t: f64| v / r * (1.0 - 2.0 * (-t / tau).exp() / (1.0 + (-period / 2.0 / tau).exp()));
        let n = 2000;
        let step = period / 2.0 / n as f64;
        let (mut t, mut volts, mut amps) = (vec![], vec![], vec![]);
        for (start, sign) in [(0.0, 1.0), (period / 2.0, -1.0)] {
            for k in 0..=n {
                let x = k as f64 * step;
                t.push(start + x);
                volts.push(sign * v);
                // The current of the part flows from its second terminal through R and L.
                amps.push(-sign * half(x));
            }
        }
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("a"), c.add_node("b"));
        c.resistor("R", a, b, r)
            .inductor("L", b, NodeId::GROUND, l, 0.0);
        let port = Port {
            a,
            b: NodeId::GROUND,
            v: volts,
            i: amps,
        };
        let linear = LinearPart::new(c, &[port], &t, 99).unwrap();
        let at = [1e-6, 2.5e-6, 4e-6, 6e-6];
        let got = linear.current("L", &at, f64::NAN).unwrap();
        for (got, want) in got
            .iter()
            .zip([half(1e-6), half(2.5e-6), half(4e-6), -half(1e-6)])
        {
            // The harmonics above 99 are missing, up to 2·V/(π·ω_0·L·100²) each.
            assert!((got - want).abs() < 5e-3, "{got} {want}");
        }
        // Harmonic k of the square wave: 4·V/(π·k); the inductance gets its part of it.
        let w = 2.0 * std::f64::consts::PI / period * 3.0;
        let want = 4.0 * v / (3.0 * std::f64::consts::PI) * (w * l) / r.hypot(w * l);
        let z = linear.voltage(b, NodeId::GROUND)[2];
        assert!((z.abs() / want - 1.0).abs() < 1e-5, "{} {want}", z.abs());
        assert!(linear.current("R", &at, 0.0).is_none());
    }
}
