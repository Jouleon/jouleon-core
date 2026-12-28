//! Linear AC analysis: the sinusoidal steady state of a circuit, one frequency at a time.
//!
//! The same modified nodal analysis as in the rest of the module, with d/dt replaced by jω: a
//! capacitor is the admittance jωC, an inductor has the branch law v_a − v_b − jωL·i = 0, a
//! transformer winding v_k − R_k·i_k − jω·Σ_j L_kj·i_j = 0 (Vlach & Singhal, *Computer Methods for
//! Circuit Analysis and Design*, 2nd ed., ch. 4). Independent sources that are not excited are 0:
//! a voltage source is a short, a current source is open.
//!
//! The analysis is linear. Switches, diodes and IGBTs have no small-signal value without an
//! operating point and are refused; the switched converter around its steady state is another
//! analysis.
//!
//! The complex system (A + jB)·(x + jy) = b + jc is solved as the real one of twice the size,
//! ```text
//! | A  −B | |x|   |b|
//! | B   A | |y| = |c|
//! ```
//! with the sparse LU of the engine; its ordering is computed once for all frequencies.

use std::ops::{Add, Div, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

use super::lu::Lu;
use super::sparse::SparseMatrix;
use super::transformer::{Magnetics, G_REF};
use super::{Circuit, ElementKind, NodeId};
use crate::{Error, Result};

/// Largest number of frequencies of one analysis (count).
pub const MAX_AC_POINTS: usize = 100_000;

/// Complex number, e.g. a phasor or an impedance; real and imaginary part have the same unit.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// 0 + j0.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// 1 + j0.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// `re` + j·`im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Magnitude, without overflow of the squares.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Angle in rad, −π … π (0 for 0).
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// True if both parts are finite.
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// 1/z; not finite for z = 0.
    pub fn recip(self) -> Self {
        Self::ONE / self
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl Neg for Complex {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

impl Div for Complex {
    type Output = Self;
    /// Smith's algorithm (R. L. Smith, "Algorithm 116: Complex division", Commun. ACM 5(8),
    /// 1962): no overflow of |o|².
    fn div(self, o: Self) -> Self {
        if o.re.abs() >= o.im.abs() {
            let r = o.im / o.re;
            let d = o.re + o.im * r;
            Self::new((self.re + self.im * r) / d, (self.im - self.re * r) / d)
        } else {
            let r = o.re / o.im;
            let d = o.re * r + o.im;
            Self::new((self.re * r + self.im) / d, (self.im * r - self.re) / d)
        }
    }
}

/// An independent source that drives an AC analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcSource {
    /// Name of a [`ElementKind::VoltageSource`] or [`ElementKind::CurrentSource`]; its waveform
    /// is not used.
    pub element: String,
    /// Phasor in V or A, in the direction of the source. Peak or RMS: the result is the same.
    pub value: Complex,
}

/// Result of [`Circuit::ac_analysis`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcResult {
    /// Frequencies in Hz as given.
    pub f: Vec<f64>,
    /// `node_voltages[j][k]`: phasor in V of `NodeId(j + 1)` at `f[k]`.
    pub node_voltages: Vec<Vec<Complex>>,
    /// `element_currents[j][k]`: phasor in A of element j (first → second terminal) at `f[k]`.
    pub element_currents: Vec<Vec<Complex>>,
}

impl AcResult {
    /// Voltage phasor (V) of node `n` against ground at `f[k]`; 0 for ground.
    pub fn voltage(&self, n: NodeId, k: usize) -> Complex {
        n.0.checked_sub(1)
            .map_or(Complex::ZERO, |j| self.node_voltages[j][k])
    }
}

/// `n` frequencies in Hz from `f_min` to `f_max` with a constant ratio, ends included.
///
/// Errors: [`Error::InvalidParameter`] unless 0 < `f_min` < `f_max`, both finite, and
/// 2 ≤ `n` ≤ [`MAX_AC_POINTS`].
pub fn log_frequencies(f_min: f64, f_max: f64, n: usize) -> Result<Vec<f64>> {
    if !(f_min.is_finite() && f_max.is_finite() && f_min > 0.0 && f_max > f_min) {
        return Err(Error::InvalidParameter(format!(
            "frequency range: 0 < f_min < f_max, both finite Hz, got {f_min} to {f_max}"
        )));
    }
    if !(2..=MAX_AC_POINTS).contains(&n) {
        return Err(Error::InvalidParameter(format!(
            "frequency range: 2 to {MAX_AC_POINTS} points, got {n}"
        )));
    }
    let step = (f_max / f_min).ln() / (n - 1) as f64;
    let mut f: Vec<f64> = (0..n).map(|k| f_min * (step * k as f64).exp()).collect();
    f[n - 1] = f_max;
    Ok(f)
}

/// The real system of twice the size: row and column 2k hold the real part of unknown k,
/// 2k + 1 the imaginary part.
struct System {
    a: SparseMatrix,
    b: Vec<f64>,
    /// The transposed matrix (without conjugation), for [`Circuit::ac_transfer`].
    transposed: bool,
}

impl System {
    fn add(&mut self, r: Option<usize>, c: Option<usize>, z: Complex) {
        let (r, c) = if self.transposed { (c, r) } else { (r, c) };
        if let (Some(r), Some(c)) = (r, c) {
            self.a.add(2 * r, 2 * c, z.re);
            self.a.add(2 * r, 2 * c + 1, -z.im);
            self.a.add(2 * r + 1, 2 * c, z.im);
            self.a.add(2 * r + 1, 2 * c + 1, z.re);
        }
    }

    fn rhs(&mut self, r: Option<usize>, z: Complex) {
        if let Some(r) = r {
            self.b[2 * r] += z.re;
            self.b[2 * r + 1] += z.im;
        }
    }

    fn admittance(&mut self, a: Option<usize>, b: Option<usize>, y: Complex) {
        self.add(a, a, y);
        self.add(b, b, y);
        self.add(a, b, -y);
        self.add(b, a, -y);
    }

    /// Branch current `k` flows a → b.
    fn kcl(&mut self, k: usize, a: Option<usize>, b: Option<usize>) {
        self.add(a, Some(k), Complex::ONE);
        self.add(b, Some(k), -Complex::ONE);
    }

    /// `g`·(v_a − v_b) in row `k`.
    fn law(&mut self, k: usize, a: Option<usize>, b: Option<usize>, g: f64) {
        self.add(Some(k), a, Complex::new(g, 0.0));
        self.add(Some(k), b, Complex::new(-g, 0.0));
    }
}

fn row(n: NodeId) -> Option<usize> {
    n.0.checked_sub(1)
}

impl Circuit {
    /// Sinusoidal steady state at the frequencies `f` (Hz) with the independent sources
    /// `sources`; all others are 0 (module `ac`). Initial values and waveforms are not used.
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid circuit, a frequency that is not finite
    /// and > 0, more than [`MAX_AC_POINTS`] of them, or a source that does not exist or is given
    /// twice; [`Error::Unsupported`] for switches, IGBTs and diodes; [`Error::SingularMatrix`]
    /// for a floating node or a loop of voltage sources, and for a lossless circuit exactly at its
    /// resonance; [`Error::NonFinite`] on overflow.
    pub fn ac_analysis(&self, sources: &[AcSource], f: &[f64]) -> Result<AcResult> {
        self.validate()?;
        if let Some(e) = self.elements.iter().find(|e| e.is_switched()) {
            return Err(Error::Unsupported(format!(
                "{}: switches and diodes in the linear AC analysis",
                e.name
            )));
        }
        self.reject_nonlinear()?;
        if f.len() > MAX_AC_POINTS {
            return Err(Error::InvalidParameter(format!(
                "AC analysis: at most {MAX_AC_POINTS} frequencies, got {}",
                f.len()
            )));
        }
        if let Some(x) = f.iter().find(|x| !(x.is_finite() && **x > 0.0)) {
            return Err(Error::InvalidParameter(format!(
                "AC analysis: frequencies must be finite and > 0 Hz, got {x}"
            )));
        }
        let mut drive = vec![Complex::ZERO; self.elements.len()];
        for (k, s) in sources.iter().enumerate() {
            let j = self
                .elements
                .iter()
                .position(|e| e.name == s.element)
                .filter(|&j| {
                    matches!(
                        self.elements[j].kind,
                        ElementKind::VoltageSource(_) | ElementKind::CurrentSource(_)
                    )
                })
                .filter(|_| sources[..k].iter().all(|o| o.element != s.element))
                .ok_or_else(|| {
                    Error::InvalidParameter(format!(
                        "AC analysis: {} must be a voltage or current source, given once",
                        s.element
                    ))
                })?;
            if !s.value.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "AC analysis: the phasor of {} must be finite",
                    s.element
                )));
            }
            drive[j] = s.value;
        }
        self.solve_ac(f, |j, _| drive[j])
    }

    /// [`Self::ac_analysis`] of a valid circuit without switches; `drive(j, k)` is the phasor of the
    /// independent source `j` (index of the element) at `f[k]`.
    pub(crate) fn solve_ac(
        &self,
        f: &[f64],
        drive: impl Fn(usize, usize) -> Complex,
    ) -> Result<AcResult> {
        let n = self.node_count();
        let (branch, mut sys) = self.ac_system(false);
        let mag = Magnetics::new(self, &[]);
        let mut out = AcResult {
            f: f.to_vec(),
            node_voltages: vec![Vec::with_capacity(f.len()); n],
            element_currents: vec![Vec::with_capacity(f.len()); self.elements.len()],
        };
        for (at_f, &f) in f.iter().enumerate() {
            let w = 2.0 * std::f64::consts::PI * f;
            self.assemble_ac(&mut sys, &branch, &mag, w);
            sys.b.iter_mut().for_each(|b| *b = 0.0);
            for (j, (e, br)) in self.elements.iter().zip(&branch).enumerate() {
                let u = drive(j, at_f);
                match (&e.kind, br) {
                    (ElementKind::VoltageSource(_), Some(k)) => sys.rhs(Some(*k), u),
                    (ElementKind::CurrentSource(_), _) => {
                        sys.rhs(row(e.a), -u);
                        sys.rhs(row(e.b), u);
                    }
                    _ => {}
                }
            }
            let x = Lu::factor(&mut sys.a)?.solve(&sys.b)?;
            let at = |k: Option<usize>| {
                k.map_or(Complex::ZERO, |k| Complex::new(x[2 * k], x[2 * k + 1]))
            };
            for (j, v) in out.node_voltages.iter_mut().enumerate() {
                v.push(at(Some(j)));
            }
            for (j, (e, br)) in self.elements.iter().zip(&branch).enumerate() {
                let v = |a, b| at(row(a)) - at(row(b));
                out.element_currents[j].push(match (&e.kind, br) {
                    (_, Some(_)) => at(*br),
                    (ElementKind::Resistor { r }, _) => v(e.a, e.b) * (1.0 / r),
                    (ElementKind::Capacitor { c, .. }, _) => v(e.a, e.b) * Complex::new(0.0, w * c),
                    (ElementKind::CurrentSource(_), _) => drive(j, at_f),
                    (ElementKind::Vccs { gm, control }, _) => v(control[0], control[1]) * *gm,
                    _ => Complex::ZERO,
                });
            }
        }
        Ok(out)
    }

    /// Rows of the branch currents, and the empty system.
    fn ac_system(&self, transposed: bool) -> (Vec<Option<usize>>, System) {
        let mut branches = self.node_count();
        let branch = self
            .elements
            .iter()
            .map(|e| {
                e.has_branch_current().then(|| {
                    branches += 1;
                    branches - 1
                })
            })
            .collect();
        let sys = System {
            a: SparseMatrix::new(2 * branches),
            b: vec![0.0; 2 * branches],
            transposed,
        };
        (branch, sys)
    }

    /// Matrix at the angular frequency `w` in rad/s.
    fn assemble_ac(&self, sys: &mut System, branch: &[Option<usize>], mag: &Magnetics, w: f64) {
        sys.a.clear_values();
        for (e, br) in self.elements.iter().zip(branch) {
            let (a, b) = (row(e.a), row(e.b));
            match (&e.kind, br) {
                (ElementKind::Resistor { r }, _) => {
                    sys.admittance(a, b, Complex::new(1.0 / r, 0.0))
                }
                (ElementKind::Capacitor { c, .. }, _) => {
                    sys.admittance(a, b, Complex::new(0.0, w * c))
                }
                (ElementKind::Inductor { l, .. }, Some(k)) => {
                    sys.kcl(*k, a, b);
                    sys.law(*k, a, b, 1.0);
                    sys.add(Some(*k), Some(*k), Complex::new(0.0, -w * l));
                }
                (ElementKind::VoltageSource(_), Some(k)) => {
                    sys.kcl(*k, a, b);
                    sys.law(*k, a, b, 1.0);
                }
                (ElementKind::Transformer { .. } | ElementKind::Winding { .. }, Some(k)) => {
                    let (r, _) = e.winding_r_i0().unwrap_or_default();
                    sys.kcl(*k, a, b);
                    sys.law(*k, a, b, 1.0);
                    sys.add(Some(*k), Some(*k), Complex::new(-r, 0.0));
                }
                (ElementKind::Vcvs { gain, control }, Some(k)) => {
                    sys.kcl(*k, a, b);
                    sys.law(*k, a, b, 1.0);
                    sys.law(*k, row(control[0]), row(control[1]), -gain);
                }
                (ElementKind::Vccs { gm, control }, _) => {
                    for (r, g) in [(a, *gm), (b, -gm)] {
                        sys.add(r, row(control[0]), Complex::new(g, 0.0));
                        sys.add(r, row(control[1]), Complex::new(-g, 0.0));
                    }
                }
                (ElementKind::OpAmp { inputs }, Some(k)) => {
                    sys.kcl(*k, a, b);
                    sys.law(*k, row(inputs[0]), row(inputs[1]), 1.0);
                }
                _ => {}
            }
        }
        for g in &mag.groups {
            for (k, &ek) in g.elements.iter().enumerate() {
                for (j, &ej) in g.elements.iter().enumerate() {
                    sys.add(branch[ek], branch[ej], Complex::new(0.0, -w * g.l(k, j)));
                }
            }
        }
        for r in &mag.refs {
            sys.add(row(*r), row(*r), Complex::new(G_REF, 0.0));
        }
    }

    /// Transfer functions at the frequencies `f` (Hz) from the sources with the indices `sources` to
    /// the voltages between the node pairs `outputs`: `[k][s][o]` is the voltage phasor o over the
    /// phasor of source s, at `f[k]`. For a valid circuit without switches.
    ///
    /// One solve with the transposed matrix gives the transfer from every source to one output (S. W.
    /// Director, R. A. Rohrer, "The generalized adjoint network and network sensitivities", IEEE
    /// Trans. Circuit Theory 16(3), 1969).
    pub(crate) fn ac_transfer(
        &self,
        f: &[f64],
        sources: &[usize],
        outputs: &[[NodeId; 2]],
    ) -> Result<Vec<Vec<Vec<Complex>>>> {
        let (branch, mut sys) = self.ac_system(true);
        let mag = Magnetics::new(self, &[]);
        f.iter()
            .map(|f| {
                self.assemble_ac(&mut sys, &branch, &mag, 2.0 * std::f64::consts::PI * f);
                let lu = Lu::factor(&mut sys.a)?;
                let mut at_f = vec![Vec::with_capacity(outputs.len()); sources.len()];
                for [a, b] in outputs {
                    sys.b.iter_mut().for_each(|b| *b = 0.0);
                    sys.rhs(row(*a), Complex::ONE);
                    sys.rhs(row(*b), -Complex::ONE);
                    let x = lu.solve(&sys.b)?;
                    let at = |k: Option<usize>| {
                        k.map_or(Complex::ZERO, |k| Complex::new(x[2 * k], x[2 * k + 1]))
                    };
                    for (h, &j) in at_f.iter_mut().zip(sources) {
                        let e = &self.elements[j];
                        h.push(match (&e.kind, branch[j]) {
                            (ElementKind::VoltageSource(_), Some(k)) => at(Some(k)),
                            (ElementKind::CurrentSource(_), _) => at(row(e.b)) - at(row(e.a)),
                            _ => Complex::ZERO,
                        });
                    }
                }
                Ok(at_f)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{TransformerWinding, Waveform};
    use std::f64::consts::PI;

    const GND: NodeId = NodeId::GROUND;
    const ZERO: Waveform = Waveform::Dc { value: 0.0 };

    fn unit(element: &str) -> AcSource {
        AcSource {
            element: element.into(),
            value: Complex::ONE,
        }
    }

    fn close(a: Complex, b: Complex, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs()
    }

    #[test]
    fn complex_division_and_angle() {
        let (a, b) = (Complex::new(3.0, -4.0), Complex::new(1.0, 2.0));
        // (3 − 4j)/(1 + 2j) = (3 − 4j)(1 − 2j)/5 = (−5 − 10j)/5
        assert!(close(a / b, Complex::new(-1.0, -2.0), 1e-15));
        assert!(close(a / b * b, a, 1e-15));
        assert!(close(
            Complex::new(0.0, 2.0).recip(),
            Complex::new(0.0, -0.5),
            1e-15
        ));
        assert!((Complex::new(0.0, -1.0).arg() + PI / 2.0).abs() < 1e-15);
        // |o|² would overflow.
        let big = Complex::new(1e200, 1e200);
        assert!(close(big / big, Complex::ONE, 1e-15));
    }

    /// Series R-L-C at 1 V: I = 1/(R + jωL + 1/(jωC)); the voltage over C is I/(jωC).
    #[test]
    fn series_resonant_circuit() {
        let (r, l, c) = (5.0, 10e-6, 100e-9);
        let mut n = Circuit::new();
        let [a, b, d] = ["a", "b", "d"].map(|x| n.add_node(x));
        n.voltage_source("V", a, GND, Waveform::Dc { value: 48.0 })
            .resistor("R", a, b, r)
            .inductor("L", b, d, l, 1.0)
            .capacitor("C", d, GND, c, 7.0);
        let f_r = 1.0 / (2.0 * PI * (l * c).sqrt());
        let f = [1e3, f_r, 1e6];
        let x = n.ac_analysis(&[unit("V")], &f).unwrap();
        for (k, f) in f.iter().enumerate() {
            let w = 2.0 * PI * f;
            let i = Complex::new(r, w * l - 1.0 / (w * c)).recip();
            for part in &x.element_currents[1..] {
                assert!(close(part[k], i, 1e-9), "{f}");
            }
            assert!(close(x.element_currents[0][k], -i, 1e-9));
            assert!(close(
                x.voltage(d, k),
                i * Complex::new(0.0, -1.0 / (w * c)),
                1e-9
            ));
        }
        assert_eq!(x.voltage(GND, 0), Complex::ZERO);
        // Not excited: everything is 0.
        let x = n.ac_analysis(&[], &f).unwrap();
        assert!(x.node_voltages.iter().flatten().all(|v| v.abs() == 0.0));
    }

    /// Transformer 10:5 with a load R on winding 2, driven by a current of 1 A into winding 1.
    /// With a = jωL_m, winding 2 carries i_2 with n·a·(1 + n·i_2) + (R_2 + jωL_σ2 + R)·i_2 = 0,
    /// n = 1/2, and v_1 = (R_1 + jωL_σ1) + a·(1 + n·i_2).
    #[test]
    fn loaded_transformer() {
        let (l_m, load) = (100e-6, 20.0);
        let winding = |a, turns, r, l_leak| TransformerWinding {
            a,
            b: GND,
            turns,
            r,
            l_leak,
            i0: 0.0,
        };
        let mut c = Circuit::new();
        let (p, s) = (c.add_node("p"), c.add_node("s"));
        c.transformer(
            "T",
            l_m,
            &[winding(p, 10.0, 0.1, 2e-6), winding(s, 5.0, 0.05, 1e-6)],
            None,
        );
        c.current_source("I", GND, p, ZERO)
            .resistor("RL", s, GND, load);
        let f = 50e3;
        let x = c.ac_analysis(&[unit("I")], &[f]).unwrap();
        let w = 2.0 * PI * f;
        let (a, n) = (Complex::new(0.0, w * l_m), 0.5);
        let i_2 = -(a * n) / (a * (n * n) + Complex::new(0.05 + load, w * 1e-6));
        let v_1 = Complex::new(0.1, w * 2e-6) + a * (Complex::ONE + i_2 * n);
        assert!(close(x.element_currents[1][0], i_2, 1e-9));
        assert!(close(x.voltage(p, 0), v_1, 1e-9));
    }

    /// Integrator with an ideal amplifier: V_out/V_in = −1/(jωRC). A VCVS and a VCCS follow it.
    #[test]
    fn controlled_elements() {
        let (r, cap, f) = (1e3, 1e-9, 20e3);
        let mut c = Circuit::new();
        let [i, m, o, e, g] = ["i", "m", "o", "e", "g"].map(|x| c.add_node(x));
        c.voltage_source("V", i, GND, ZERO)
            .resistor("R", i, m, r)
            .capacitor("C", m, o, cap, 0.0)
            .add("U", o, GND, ElementKind::OpAmp { inputs: [GND, m] })
            .vcvs("E", e, GND, [o, GND], 3.0)
            .resistor("RE", e, GND, 10.0)
            .vccs("G", GND, g, [o, GND], 0.1)
            .resistor("RG", g, GND, 50.0);
        let x = c.ac_analysis(&[unit("V")], &[f]).unwrap();
        let want = -Complex::new(0.0, 2.0 * PI * f * r * cap).recip();
        assert!(close(x.voltage(o, 0), want, 1e-9));
        assert!(close(x.voltage(e, 0), want * 3.0, 1e-9));
        assert!(close(x.voltage(g, 0), want * 5.0, 1e-9));
        assert!(close(x.element_currents[6][0], want * 0.1, 1e-9));
    }

    /// The transfer functions equal the voltages of one analysis per source, also where the matrix is
    /// not symmetric (controlled sources, a transformer).
    #[test]
    fn transfer_functions_equal_one_analysis_per_source() {
        let mut c = Circuit::new();
        let [a, b, d, e, g] = ["a", "b", "d", "e", "g"].map(|x| c.add_node(x));
        c.voltage_source("V", a, GND, ZERO)
            .resistor("R", a, b, 5.0)
            .inductor("L", b, d, 3e-6, 0.0)
            .capacitor("C", d, GND, 1e-8, 0.0)
            .current_source("I", d, b, ZERO)
            .vccs("G", GND, e, [d, b], 0.02)
            .resistor("RG", e, GND, 50.0)
            .vcvs("E", g, GND, [e, a], 3.0);
        let f = [1e5, 1e6];
        let out = [[d, GND], [e, b], [GND, a], [g, d]];
        let h = c.ac_transfer(&f, &[0, 4], &out).unwrap();
        for (s, name) in ["V", "I"].iter().enumerate() {
            let x = c.ac_analysis(&[unit(name)], &f).unwrap();
            for (k, h) in h.iter().enumerate() {
                for (o, [p, m]) in out.iter().enumerate() {
                    let want = x.voltage(*p, k) - x.voltage(*m, k);
                    assert!((h[s][o] - want).abs() < 1e-12 * (1.0 + want.abs()));
                }
            }
        }
    }

    #[test]
    fn frequencies_on_a_logarithmic_scale() {
        let f = log_frequencies(1e3, 1e6, 4).unwrap();
        for (a, b) in f.iter().zip([1e3, 1e4, 1e5, 1e6]) {
            assert!((a / b - 1.0).abs() < 1e-12);
        }
        assert_eq!(f[3], 1e6);
        for (a, b, n) in [
            (0.0, 1.0, 3),
            (2.0, 1.0, 3),
            (1.0, f64::NAN, 3),
            (1.0, 2.0, 1),
        ] {
            assert!(log_frequencies(a, b, n).is_err());
        }
    }

    #[test]
    fn bad_input_is_an_error() {
        let mut c = Circuit::new();
        let (a, b) = (c.add_node("a"), c.add_node("b"));
        c.voltage_source("V", a, GND, ZERO).resistor("R", a, b, 1.0);
        let e = |s: &[AcSource], f: &[f64], c: &Circuit| c.ac_analysis(s, f).unwrap_err();
        assert!(matches!(
            e(&[unit("R")], &[1.0], &c),
            Error::InvalidParameter(_)
        ));
        assert!(matches!(
            e(&[unit("X")], &[1.0], &c),
            Error::InvalidParameter(_)
        ));
        assert!(matches!(
            e(&[unit("V"), unit("V")], &[1.0], &c),
            Error::InvalidParameter(_)
        ));
        for f in [0.0, -1.0, f64::NAN] {
            assert!(matches!(
                e(&[unit("V")], &[f], &c),
                Error::InvalidParameter(_)
            ));
        }
        let mut floating = c.clone();
        let (x, y) = (floating.add_node("x"), floating.add_node("y"));
        floating.capacitor("C", x, y, 1e-9, 0.0);
        assert_eq!(e(&[unit("V")], &[1e3], &floating), Error::SingularMatrix);
        c.diode("D", b, GND, 0.1, 1e6, 0.7);
        assert!(matches!(e(&[unit("V")], &[1.0], &c), Error::Unsupported(_)));
    }
}
