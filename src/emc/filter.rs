//! EMC filter as a linear network: insertion loss, output impedance and resonances.
//!
//! **Insertion loss** (CISPR 17): the voltage at the load without the filter over the voltage with
//! it, 20·lg|V_0/V|, for a source with the impedance Z_s and a load Z_l. The source is the
//! converter, the load the supply side.
//!
//! - Common mode: both lines in parallel against the reference, V_0/U = Z_l/(Z_s + Z_l).
//! - Differential mode: the source and the load lie between the lines, their centres at the
//!   reference, so that a symmetrical filter sees no common-mode voltage.
//!
//! With the usual 50 Ω on both sides the curve compares with data sheets. A real converter is far
//! from 50 Ω: its common mode comes through small capacitances (high impedance), its
//! differential mode from the DC link capacitor (low impedance), and an artificial network loads
//! the filter with 25 Ω (common mode) and 100 Ω (differential mode).
//!
//! **Output impedance**: between the two converter terminals, the supply side closed by the
//! impedance of the supply. A converter that draws constant power has the negative input
//! resistance −V²/P; the filter does not make it oscillate as long as its output impedance stays
//! below V²/P (R. D. Middlebrook, "Input filter considerations in design and application of
//! switching regulators", IEEE IAS Annual Meeting, 1976).
//!
//! All results are those of the circuit: a capacitor without its series inductance goes on
//! filtering at frequencies at which a real one no longer does.

use serde::{Deserialize, Serialize};

use crate::circuit::{AcSource, Circuit, Complex, ElementKind, NodeId, Waveform};
use crate::passives::{check_non_negative, check_positive};
use crate::{Error, Result};

/// Frequencies per decade of the search for resonances (count).
const SEARCH_PER_DECADE: f64 = 50.0;

/// Largest number of resonances of one curve (count).
const MAX_RESONANCES: usize = 20;

const GND: NodeId = NodeId::GROUND;

/// Impedance R + jωL + 1/(jωC).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeriesImpedance {
    /// Resistance in Ω (finite, ≥ 0).
    pub r: f64,
    /// Inductance in H (finite, ≥ 0).
    pub l: f64,
    /// Capacitance in F (finite, > 0); `None`: no capacitor.
    pub c: Option<f64>,
}

impl SeriesImpedance {
    /// A resistance `r` in Ω.
    pub const fn resistive(r: f64) -> Self {
        Self { r, l: 0.0, c: None }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        check_non_negative("filter termination r (Ω)", self.r)?;
        check_non_negative("filter termination l (H)", self.l)?;
        match self.c {
            Some(c) => check_positive("filter termination c (F)", c),
            None => Ok(()),
        }
    }

    /// Impedance in Ω at `f` in Hz (> 0).
    pub fn at(&self, f: f64) -> Complex {
        let w = 2.0 * std::f64::consts::PI * f;
        Complex::new(self.r, w * self.l - self.c.map_or(0.0, |c| 1.0 / (w * c)))
    }

    /// `k` times the impedance.
    fn times(&self, k: f64) -> Self {
        Self {
            r: self.r * k,
            l: self.l * k,
            c: self.c.map(|c| c / k),
        }
    }

    /// Adds the impedance between `a` and `b`; a short circuit if it is 0.
    fn add_to(&self, c: &mut Circuit, name: &str, a: NodeId, b: NodeId) {
        let mut at = a;
        let last = [self.r > 0.0, self.l > 0.0, self.c.is_some()]
            .iter()
            .rposition(|x| *x);
        let Some(last) = last else {
            c.voltage_source(name, a, b, Waveform::Dc { value: 0.0 });
            return;
        };
        for k in 0..=last {
            let part = format!("{name}.{k}");
            let value = [Some(self.r), Some(self.l), self.c][k].filter(|x| *x > 0.0);
            let Some(x) = value else { continue };
            let to = if k == last { b } else { c.add_node(&part) };
            match k {
                0 => c.resistor(&part, at, to, x),
                1 => c.inductor(&part, at, to, x, 0.0),
                _ => c.capacitor(&part, at, to, x, 0.0),
            };
            at = to;
        }
    }
}

/// Terminals of a filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPorts {
    /// Both lines on the supply side.
    pub line: [NodeId; 2],
    /// Both lines on the converter side.
    pub converter: [NodeId; 2],
    /// Reference (protective earth, chassis).
    pub reference: NodeId,
}

/// Source and load of [`insertion_loss`], each as the impedance of the whole mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FilterTerminations {
    /// Common mode, converter side (source).
    pub source_cm: SeriesImpedance,
    /// Common mode, supply side (load; R > 0).
    pub load_cm: SeriesImpedance,
    /// Differential mode, converter side (source).
    pub source_dm: SeriesImpedance,
    /// Differential mode, supply side (load; R > 0).
    pub load_dm: SeriesImpedance,
}

impl FilterTerminations {
    /// 50 Ω on both sides for both modes, as in data sheets.
    pub const DATA_SHEET: Self = Self {
        source_cm: SeriesImpedance::resistive(50.0),
        load_cm: SeriesImpedance::resistive(50.0),
        source_dm: SeriesImpedance::resistive(50.0),
        load_dm: SeriesImpedance::resistive(50.0),
    };

    /// Two networks of 50 Ω on the supply side: 25 Ω for the common mode (both in parallel) and
    /// 100 Ω for the differential mode (both in series), with the given impedances of the
    /// converter.
    pub const fn artificial_network(
        source_cm: SeriesImpedance,
        source_dm: SeriesImpedance,
    ) -> Self {
        Self {
            source_cm,
            load_cm: SeriesImpedance::resistive(25.0),
            source_dm,
            load_dm: SeriesImpedance::resistive(100.0),
        }
    }
}

/// A resonance: an extreme value of a curve over the frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Resonance {
    /// Frequency in Hz.
    pub f: f64,
    /// Value of the curve there, in its unit.
    pub value: f64,
}

/// Result of [`insertion_loss`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsertionLoss {
    /// Frequencies in Hz.
    pub f: Vec<f64>,
    /// Common mode in dB; negative where the filter amplifies.
    pub cm: Vec<f64>,
    /// Differential mode in dB.
    pub dm: Vec<f64>,
    /// Local minima of the common mode (dB) between the first and the last frequency.
    pub cm_minima: Vec<Resonance>,
    /// Local minima of the differential mode (dB).
    pub dm_minima: Vec<Resonance>,
}

/// Result of [`output_impedance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputImpedance {
    /// Frequencies in Hz.
    pub f: Vec<f64>,
    /// Impedance in Ω.
    pub z: Vec<Complex>,
    /// Local maxima of the magnitude in Ω between the first and the last frequency.
    pub maxima: Vec<Resonance>,
}

impl OutputImpedance {
    /// Largest magnitude in Ω, of the curve and of its maxima; 0 without a point.
    pub fn largest(&self) -> f64 {
        let curve = self.z.iter().map(|z| z.abs());
        let maxima = self.maxima.iter().map(|m| m.value);
        curve.chain(maxima).fold(0.0, f64::max)
    }

    /// Distance in dB between the input resistance V²/P of a converter that draws the constant
    /// power `p` in W (> 0) at the voltage `v` in V (> 0) and the largest output impedance:
    /// 20·lg(V²/(P·|Z|_max)). 0 or less: the filter can make the converter oscillate; 6 dB is a
    /// usual reserve.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values or a curve without a point.
    pub fn stability_margin(&self, v: f64, p: f64) -> Result<f64> {
        check_positive("converter input voltage (V)", v)?;
        check_positive("converter input power (W)", p)?;
        check_positive("largest output impedance (Ω)", self.largest())?;
        Ok(20.0 * (v * v / (p * self.largest())).log10())
    }
}

/// Insertion loss of the filter `c` for both modes at the frequencies `f` in Hz (ascending, > 0).
///
/// `c` holds the parts of the filter only, without the converter, the supply and the artificial
/// networks. Independent sources in it are 0.
///
/// Errors: [`Error::InvalidParameter`] for invalid terminations, frequencies or ports, e.g. a line
/// that is the reference; [`Error::SingularMatrix`] if a part has no connection; those of
/// [`Circuit::ac_analysis`].
pub fn insertion_loss(
    c: &Circuit,
    ports: FilterPorts,
    terminations: &FilterTerminations,
    f: &[f64],
) -> Result<InsertionLoss> {
    let t = terminations;
    for z in [&t.source_cm, &t.load_cm, &t.source_dm, &t.load_dm] {
        z.validate()?;
    }
    check_positive("filter load r, common mode (Ω)", t.load_cm.r)?;
    check_positive("filter load r, differential mode (Ω)", t.load_dm.r)?;
    let (base, ports) = prepare(c, ports, f)?;
    let zero = Waveform::Dc { value: 0.0 };

    let mut cm = base.clone();
    let u = cm.add_node("cm.source");
    cm.voltage_source("cm.U", u, GND, zero.clone());
    t.source_cm.add_to(&mut cm, "cm.ZS", u, ports.converter[0]);
    t.load_cm.add_to(&mut cm, "cm.ZL", ports.line[0], GND);
    for (name, [a, b]) in [("cm.S", ports.converter), ("cm.L", ports.line)] {
        cm.voltage_source(name, a, b, zero.clone());
    }
    let cm_db = |f: &[f64]| -> Result<Vec<f64>> {
        let x = cm.ac_analysis(&[unit("cm.U", 1.0)], f)?;
        loss(f, &t.source_cm, &t.load_cm, |k| x.voltage(ports.line[0], k))
    };

    let mut dm = base;
    for k in 0..2 {
        let u = dm.add_node(&format!("dm.source{k}"));
        dm.voltage_source(&format!("dm.U{k}"), u, GND, zero.clone());
        let (zs, zl) = (t.source_dm.times(0.5), t.load_dm.times(0.5));
        zs.add_to(&mut dm, &format!("dm.ZS{k}"), u, ports.converter[k]);
        zl.add_to(&mut dm, &format!("dm.ZL{k}"), ports.line[k], GND);
    }
    let dm_db = |f: &[f64]| -> Result<Vec<f64>> {
        let x = dm.ac_analysis(&[unit("dm.U0", 0.5), unit("dm.U1", -0.5)], f)?;
        loss(f, &t.source_dm, &t.load_dm, |k| {
            x.voltage(ports.line[0], k) - x.voltage(ports.line[1], k)
        })
    };

    let minima = |curve: &dyn Fn(&[f64]) -> Result<Vec<f64>>| -> Result<Vec<Resonance>> {
        let max = maxima(f, |f| curve(f).map(|x| x.iter().map(|x| -x).collect()))?;
        Ok(max
            .into_iter()
            .map(|m| Resonance {
                value: -m.value,
                ..m
            })
            .collect())
    };
    Ok(InsertionLoss {
        f: f.to_vec(),
        cm: cm_db(f)?,
        dm: dm_db(f)?,
        cm_minima: minima(&cm_db)?,
        dm_minima: minima(&dm_db)?,
    })
}

/// Output impedance of the filter `c` between its converter terminals at the frequencies `f` in Hz
/// (ascending, > 0), with the impedance `supply` between the lines on the supply side. `c` is as
/// for [`insertion_loss`]; capacitors at the converter input belong to it if they are to count.
///
/// Errors: as [`insertion_loss`].
pub fn output_impedance(
    c: &Circuit,
    ports: FilterPorts,
    supply: &SeriesImpedance,
    f: &[f64],
) -> Result<OutputImpedance> {
    supply.validate()?;
    let (mut c, ports) = prepare(c, ports, f)?;
    // The centre of the supply at the reference defines the potentials.
    for (k, line) in ports.line.into_iter().enumerate() {
        let z = supply.times(0.5);
        z.add_to(&mut c, &format!("out.Z{k}"), line, GND);
    }
    let [a, b] = ports.converter;
    c.current_source("out.I", b, a, Waveform::Dc { value: 0.0 });
    let z = |f: &[f64]| -> Result<Vec<Complex>> {
        let x = c.ac_analysis(&[unit("out.I", 1.0)], f)?;
        Ok((0..f.len())
            .map(|k| x.voltage(a, k) - x.voltage(b, k))
            .collect())
    };
    Ok(OutputImpedance {
        f: f.to_vec(),
        z: z(f)?,
        maxima: maxima(f, |f| {
            z(f).map(|z| z.into_iter().map(Complex::abs).collect())
        })?,
    })
}

fn unit(element: &str, value: f64) -> AcSource {
    AcSource {
        element: element.into(),
        value: Complex::new(value, 0.0),
    }
}

/// 20·lg|V_0/V| with V_0 = Z_l/(Z_s + Z_l) at 1 V.
fn loss(
    f: &[f64],
    source: &SeriesImpedance,
    load: &SeriesImpedance,
    v: impl Fn(usize) -> Complex,
) -> Result<Vec<f64>> {
    f.iter()
        .enumerate()
        .map(|(k, &f)| {
            let v_0 = load.at(f) / (source.at(f) + load.at(f));
            let a = 20.0 * (v_0.abs() / v(k).abs()).log10();
            if a.is_finite() {
                Ok(a)
            } else {
                Err(Error::NonFinite(format!(
                    "insertion loss at {f} Hz: no signal passes the filter"
                )))
            }
        })
        .collect()
}

/// The circuit with the reference as ground, and its ports. The ground of a circuit is only a
/// name, so the two nodes change places.
fn prepare(c: &Circuit, ports: FilterPorts, f: &[f64]) -> Result<(Circuit, FilterPorts)> {
    let bad = |m: &str| Err(Error::InvalidParameter(format!("filter: {m}")));
    if f.is_empty() || f.windows(2).any(|w| w[0] >= w[1]) {
        return bad("needs ascending frequencies");
    }
    let [l, k] = [ports.line, ports.converter];
    if l.iter().chain(&k).any(|n| *n == ports.reference) {
        return bad("a line is the reference: the modes are not defined");
    }
    if l[0] == l[1] || k[0] == k[1] {
        return bad("the two lines are the same node");
    }
    let all = [l[0], l[1], k[0], k[1], ports.reference];
    if all.iter().any(|n| n.0 > c.node_count()) {
        return bad("a port is not a node of the circuit");
    }
    let swap = |n: NodeId| match n {
        n if n == ports.reference => GND,
        GND => ports.reference,
        n => n,
    };
    let mut c = c.clone();
    for e in &mut c.elements {
        e.a = swap(e.a);
        e.b = swap(e.b);
        match &mut e.kind {
            ElementKind::Vcvs { control: n, .. }
            | ElementKind::Vccs { control: n, .. }
            | ElementKind::OpAmp { inputs: n } => *n = n.map(swap),
            _ => {}
        }
    }
    let ports = FilterPorts {
        line: l.map(swap),
        converter: k.map(swap),
        reference: GND,
    };
    // A node without a part, e.g. the former ground, would make the system singular.
    let used = |c: &Circuit, n: NodeId| {
        c.elements.iter().any(|e| e.a == n || e.b == n) || all.map(swap).contains(&n)
    };
    for n in (1..=c.node_count()).map(NodeId) {
        if !used(&c, n) {
            c.resistor(&format!("unused.{}", n.0), n, GND, 1.0);
        }
    }
    Ok((c, ports))
}

/// Local maxima of `curve` between the first and the last frequency of `f`: a logarithmic grid,
/// then the golden-section search around each of its maxima (Press et al., *Numerical Recipes*,
/// 3rd ed., section 10.2). The highest ones if there are too many.
fn maxima(f: &[f64], curve: impl Fn(&[f64]) -> Result<Vec<f64>>) -> Result<Vec<Resonance>> {
    let (lo, hi) = (f[0], f[f.len() - 1]);
    if lo >= hi {
        return Ok(Vec::new());
    }
    let n = ((hi / lo).log10() * SEARCH_PER_DECADE).ceil().max(4.0) as usize + 1;
    let x: Vec<f64> = (0..n)
        .map(|k| lo.ln() + (hi / lo).ln() * k as f64 / (n - 1) as f64)
        .collect();
    let at = |x: f64| curve(&[x.exp()]).map(|y| y[0]);
    let y = curve(&x.iter().map(|x| x.exp()).collect::<Vec<_>>())?;
    let mut peaks: Vec<usize> = (1..n - 1)
        .filter(|&k| y[k] > y[k - 1] && y[k] >= y[k + 1])
        // Rounding on a flat curve is no resonance.
        .filter(|&k| y[k] - y[k - 1].min(y[k + 1]) > 1e-6 * y[k].abs())
        .collect();
    peaks.sort_by(|a, b| y[*b].total_cmp(&y[*a]));
    peaks.truncate(MAX_RESONANCES);
    peaks.sort_unstable();
    let ratio = 0.5 * (5f64.sqrt() - 1.0);
    peaks
        .into_iter()
        .map(|k| {
            let (mut a, mut b) = (x[k - 1], x[k + 1]);
            let (mut p, mut q) = (b - ratio * (b - a), a + ratio * (b - a));
            let (mut yp, mut yq) = (at(p)?, at(q)?);
            while b - a > 1e-7 {
                if yp > yq {
                    (b, q, yq) = (q, p, yp);
                    p = b - ratio * (b - a);
                    yp = at(p)?;
                } else {
                    (a, p, yp) = (p, q, yq);
                    q = a + ratio * (b - a);
                    yq = at(q)?;
                }
            }
            let x = 0.5 * (a + b);
            Ok(Resonance {
                f: x.exp(),
                value: at(x)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::log_frequencies;
    use crate::emc::{damping_branch, CommonModeChoke};
    use std::f64::consts::PI;

    /// Filter with C_x at the line, L_dm/2 in each line and C_y at the converter, all ideal.
    fn lc(l_dm: f64, c_x: f64, c_y: f64) -> (Circuit, FilterPorts) {
        let mut c = Circuit::new();
        let [l1, l2, k1, k2, pe] = ["l1", "l2", "k1", "k2", "pe"].map(|n| c.add_node(n));
        c.capacitor("CX", l1, l2, c_x, 0.0)
            .inductor("L1", l1, k1, l_dm / 2.0, 0.0)
            .inductor("L2", l2, k2, l_dm / 2.0, 0.0)
            .capacitor("CY1", k1, pe, c_y, 0.0)
            .capacitor("CY2", k2, pe, c_y, 0.0);
        let ports = FilterPorts {
            line: [l1, l2],
            converter: [k1, k2],
            reference: pe,
        };
        (c, ports)
    }

    /// Series element Z between 50 Ω and 50 Ω, then a shunt: closed forms by hand.
    /// Common mode: shunt 2·C_y at the source, then L/4 (both lines in parallel).
    /// Differential mode: shunt C_y/2 at the source, series L_dm, shunt C_x at the load.
    #[test]
    fn insertion_loss_matches_the_closed_form() {
        let (l_dm, c_x, c_y) = (20e-6, 1e-6, 10e-9);
        let (c, ports) = lc(l_dm, c_x, c_y);
        let f = log_frequencies(1e3, 30e6, 60).unwrap();
        let il = insertion_loss(&c, ports, &FilterTerminations::DATA_SHEET, &f).unwrap();
        for (k, &f) in f.iter().enumerate() {
            let w = 2.0 * PI * f;
            let y = |c: f64| Complex::new(0.0, w * c);
            // V/U = Z_l/((1 + Z_s·Y_1)·(Z + Z_l') + Z_s)·Z_l'/Z_l, Z_l' = Z_l ∥ 1/Y_2.
            let want = |y1: Complex, z: Complex, y2: Complex| {
                let zl = (Complex::new(1.0 / 50.0, 0.0) + y2).recip();
                let v = zl / ((Complex::ONE + y1 * 50.0) * (z + zl) + Complex::new(50.0, 0.0));
                20.0 * (0.5 / v.abs()).log10()
            };
            let cm = want(
                y(2.0 * c_y),
                Complex::new(0.0, w * l_dm / 4.0),
                Complex::ZERO,
            );
            let dm = want(y(c_y / 2.0), Complex::new(0.0, w * l_dm), y(c_x));
            assert!((il.cm[k] - cm).abs() < 1e-6, "{f}: {} / {cm}", il.cm[k]);
            assert!((il.dm[k] - dm).abs() < 1e-6, "{f}: {} / {dm}", il.dm[k]);
        }
    }

    /// L-C filter from a stiff supply: Z_out = jωL/(1 − ω²LC + jωL/R) with a resistor R across
    /// C; at f_0 = 1/(2π√(LC)) the maximum is R.
    #[test]
    fn output_impedance_matches_the_closed_form() {
        let (l, c_b, r) = (20e-6, 2e-6, 40.0);
        let (mut c, mut ports) = lc(l, 1e-6, 1e-12);
        let [k1, k2] = ports.converter;
        c.capacitor("CB", k1, k2, c_b, 0.0)
            .resistor("RB", k1, k2, r);
        let f = log_frequencies(1e3, 1e6, 40).unwrap();
        let stiff = SeriesImpedance::resistive(0.0);
        let out = output_impedance(&c, ports, &stiff, &f).unwrap();
        for (z, &f) in out.z.iter().zip(&f) {
            let w = 2.0 * PI * f;
            let y = Complex::new(1.0 / r, w * c_b - 1.0 / (w * l));
            assert!((*z - y.recip()).abs() < 1e-4 * z.abs(), "{f}");
        }
        assert_eq!(out.maxima.len(), 1);
        let f_0 = 1.0 / (2.0 * PI * (l * c_b).sqrt());
        assert!((out.maxima[0].f / f_0 - 1.0).abs() < 1e-4);
        assert!((out.maxima[0].value / r - 1.0).abs() < 1e-4);
        // 48 V, 28.8 W: V²/P = 80 Ω, 6.02 dB above 40 Ω.
        let m = out.stability_margin(48.0, 28.8).unwrap();
        assert!((m - 6.0206).abs() < 1e-2, "{m}");
        assert!(out.stability_margin(48.0, 0.0).is_err());
        // The ground of the circuit may be any node.
        for e in &mut c.elements {
            for n in [&mut e.a, &mut e.b] {
                *n = match *n {
                    n if n == k2 => GND,
                    GND => k2,
                    n => n,
                };
            }
        }
        ports.converter[1] = GND;
        let other = output_impedance(&c, ports, &stiff, &f).unwrap();
        for (a, b) in out.z.iter().zip(&other.z) {
            assert!((*a - *b).abs() < 1e-9 * a.abs());
        }
    }

    /// With the optimum damping branch the maximum of the output impedance is
    /// √(L/C)·√(2·(2 + n))/n; other resistors give a higher one.
    #[test]
    fn damping_branch_has_the_predicted_maximum() {
        let (l, c_b) = (10e-6, 1e-6);
        let f = log_frequencies(1e3, 3e6, 60).unwrap();
        for n in [2.0, 4.0, 10.0] {
            let d = damping_branch(l, c_b, n).unwrap();
            let peak = |r_d: f64| {
                let (mut c, ports) = lc(l, 1e-6, 1e-13);
                let [k1, k2] = ports.converter;
                let m = c.add_node("m");
                c.capacitor("CB", k1, k2, c_b, 0.0)
                    .resistor("RD", k1, m, r_d)
                    .capacitor("CD", m, k2, d.c_d, 0.0);
                output_impedance(&c, ports, &SeriesImpedance::resistive(0.0), &f)
                    .unwrap()
                    .largest()
            };
            let z = peak(d.r_d);
            assert!(
                (z / d.z_max - 1.0).abs() < 1e-3,
                "n = {n}: {z} / {}",
                d.z_max
            );
            assert!(peak(1.3 * d.r_d) > z && peak(d.r_d / 1.3) > z);
        }
    }

    /// A choke with both windings: the common mode sees L_m + L_σ/2, the differential mode 2·L_σ.
    #[test]
    fn choke_acts_on_both_modes() {
        let choke = CommonModeChoke::from_data_sheet(2e-3, 20e-6, 0.0).unwrap();
        let mut c = Circuit::new();
        let [l1, l2, k1, k2] = ["l1", "l2", "k1", "k2"].map(|n| c.add_node(n));
        choke
            .add_to(&mut c, "L", [(k1, l1), (k2, l2)], &Default::default())
            .unwrap();
        let ports = FilterPorts {
            line: [l1, l2],
            converter: [k1, k2],
            reference: GND,
        };
        let f = 100e3;
        let il = insertion_loss(&c, ports, &FilterTerminations::DATA_SHEET, &[f]).unwrap();
        // V_0/V = (100 Ω + jωL)/100 Ω.
        let want = |l: f64| 20.0 * Complex::new(1.0, 2.0 * PI * f * l / 100.0).abs().log10();
        assert!((il.cm[0] - want(1.99e-3 + 5e-6)).abs() < 1e-6);
        assert!((il.dm[0] - want(20e-6)).abs() < 1e-6);
        assert!(il.cm_minima.is_empty());
    }

    /// Resonance of an undamped filter between a low-impedance source and 100 Ω: Q = R·√(C/L), at
    /// the maximum of the transfer function the filter amplifies by about 20·lg Q.
    #[test]
    fn insertion_gain_at_the_resonance() {
        let (l, c_x) = (20e-6, 1e-6);
        let (c, ports) = lc(l, c_x, 1e-12);
        let t = FilterTerminations::artificial_network(
            SeriesImpedance::resistive(25.0),
            SeriesImpedance::resistive(0.0),
        );
        let f = log_frequencies(1e3, 1e6, 7).unwrap();
        let il = insertion_loss(&c, ports, &t, &f).unwrap();
        let q = 100.0 * (c_x / l).sqrt();
        // |H| = 1/|1 − x² + jx/Q| has its maximum Q/√(1 − 1/(4Q²)) at x² = 1 − 1/(2Q²).
        let peak = q / (1.0 - 0.25 / (q * q)).sqrt();
        let f_r = (1.0 - 0.5 / (q * q)).sqrt() / (2.0 * PI * (l * c_x).sqrt());
        assert_eq!(il.dm_minima.len(), 1, "{:?}", il.dm_minima);
        assert!((il.dm_minima[0].value + 20.0 * peak.log10()).abs() < 1e-3);
        assert!((il.dm_minima[0].f / f_r - 1.0).abs() < 1e-3);
    }

    #[test]
    fn bad_input_is_an_error() {
        let (c, ports) = lc(20e-6, 1e-6, 1e-9);
        let t = FilterTerminations::DATA_SHEET;
        assert!(insertion_loss(&c, ports, &t, &[]).is_err());
        assert!(insertion_loss(&c, ports, &t, &[2.0, 1.0]).is_err());
        let at_reference = FilterPorts {
            reference: ports.line[0],
            ..ports
        };
        assert!(insertion_loss(&c, at_reference, &t, &[1e5]).is_err());
        let same = FilterPorts {
            line: [ports.line[0]; 2],
            ..ports
        };
        assert!(insertion_loss(&c, same, &t, &[1e5]).is_err());
        let short = FilterTerminations {
            load_dm: SeriesImpedance::resistive(0.0),
            ..t
        };
        assert!(insertion_loss(&c, ports, &short, &[1e5]).is_err());
        assert!(output_impedance(&c, ports, &SeriesImpedance::resistive(-1.0), &[1e5]).is_err());
    }
}
