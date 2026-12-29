//! Characteristics of non-linear reactive elements: the flux linkage ψ(i) of a saturating inductor
//! ([`super::ElementKind::SaturableInductor`]) and the charge q(v) of a voltage-dependent capacitor
//! ([`super::ElementKind::NonlinearCapacitor`]).
//!
//! **Why flux and charge.** The element law is v = dψ/dt or i = dq/dt. The transient integrates ψ or q
//! itself, not L(i)·di/dt or C(v)·dv/dt: then the flux after a pulse is the volt-seconds of the pulse and
//! the charge after a current pulse is its ampere-seconds, whatever the shape of the characteristic
//! (Chua & Lin, *Computer-Aided Analysis of Electronic Circuits*, 1975, ch. 1 and 11; L. O. Chua,
//! C. A. Desoer, E. S. Kuh, *Linear and Nonlinear Circuits*, 1987, ch. 6).
//!
//! **Representation.** [`ReactiveCurve`] is piecewise linear and strictly increasing, with the
//! outermost slopes continued beyond the table. Inside one segment the element is a linear L or C with
//! an offset, so a step of the transient is solved exactly by finding the segment of its end point
//! (documentation of [`super::Circuit::switching_transient`]).
//!
//! **Which inductance is which.** Data sheets and measurements give one of two different values:
//!
//! - the *incremental* (small-signal, differential) inductance dψ/di at a bias current, as a bridge
//!   with DC bias measures it: [`ReactiveCurve::from_incremental`];
//! - the *apparent* (secant, large-signal) inductance ψ/i, as a field solution gives it from the flux
//!   linkage: [`ReactiveCurve::from_apparent`].
//!
//! For a ceramic capacitor the derating curve over the DC bias is the incremental capacitance
//! dq/dv: [`ReactiveCurve::from_derating`].

use serde::{Deserialize, Serialize};

use crate::losses::PermeabilityBias;
use crate::passives::{DcBiasDerating, MagneticPath};
use crate::{Error, Result};

/// Most points of a [`ReactiveCurve`] (count).
pub const MAX_CURVE_POINTS: usize = 10_000;

/// Largest relative change of the slope from one segment to the next when a table of slopes is
/// integrated ([`ReactiveCurve::from_incremental`]), and between the halves of a segment when a formula
/// is sampled (dimensionless).
const SLOPE_STEP: f64 = 0.02;

/// Equal parts of the range of a characteristic that is given by a formula (count), which are then
/// halved where it bends.
const PARTS: usize = 64;

/// Most halvings of one of these parts (count).
const HALVINGS: u32 = 16;

/// A piecewise-linear, strictly increasing characteristic y(x): flux linkage ψ in Wb over the current i
/// in A, or charge q in C over the voltage v in V. Its slope is the incremental inductance in H or
/// capacitance in F. Outside the table the first and last slopes continue.
///
/// Only differences of y have a meaning; an offset of the whole table changes nothing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveCurve {
    /// x of the points: current in A or voltage in V (finite, strictly increasing, at least 2 and at
    /// most [`MAX_CURVE_POINTS`]).
    pub x: Vec<f64>,
    /// y of the points: flux linkage in Wb or charge in C (finite, strictly increasing).
    pub y: Vec<f64>,
}

fn invalid<T>(m: impl Into<String>) -> Result<T> {
    Err(Error::InvalidParameter(m.into()))
}

/// Checks that `v` in `unit` is finite and > 0.
fn positive(what: &str, v: f64, unit: &str) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        invalid(format!("{what} must be finite and > 0 {unit}, got {v}"))
    }
}

/// `x` of a table: finite, from ≥ 0 upwards, strictly increasing, as many entries as `values`.
fn check_half_table(what: &str, x: &[f64], values: &[f64]) -> Result<()> {
    let ok = !x.is_empty()
        && x.len() <= MAX_CURVE_POINTS / 2
        && x.len() == values.len()
        && x[0] >= 0.0
        && x.iter().chain(values).all(|v| v.is_finite())
        && x.windows(2).all(|w| w[0] < w[1]);
    if ok {
        Ok(())
    } else {
        invalid(format!(
            "{what}: the current or voltage must start at 0 or above and increase strictly, with one \
             value per point (at most {} points)",
            MAX_CURVE_POINTS / 2
        ))
    }
}

impl ReactiveCurve {
    /// Characteristic through the points (`x`, `y`) of the whole range, e.g. of a core with a
    /// permanent magnet or of a junction capacitance, which are not symmetric.
    ///
    /// Errors: [`Error::InvalidParameter`] for a table outside the ranges of the fields.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Result<Self> {
        let c = Self { x, y };
        c.validate()?;
        Ok(c)
    }

    /// Characteristic with y(−x) = −y(x) from its half for x ≥ 0: current in A and flux linkage in Wb,
    /// or voltage in V and charge in C. The point (0, 0) is added if the table does not start there.
    ///
    /// Errors: [`Error::InvalidParameter`] if x or y does not increase strictly from (0, 0).
    pub fn symmetric(x: &[f64], y: &[f64]) -> Result<Self> {
        check_half_table("characteristic", x, y)?;
        let skip = usize::from(x[0] == 0.0);
        if skip == 1 && y[0] != 0.0 {
            return invalid(format!("the characteristic must be 0 at 0, got {}", y[0]));
        }
        // The slope is the same on both sides of 0, so 0 itself is no point of the table.
        let half = || x.iter().zip(y).skip(skip);
        let points = half()
            .rev()
            .map(|(a, b)| (-a, -b))
            .chain(half().map(|(a, b)| (*a, *b)));
        let (x, y) = points.unzip();
        Self::new(x, y)
    }

    /// Characteristic from the incremental inductance dψ/di in H over the bias current in A, or the
    /// incremental capacitance dq/dv in F over the bias voltage in V, for x ≥ 0 and symmetric to 0.
    /// Below the first point the first value holds, above the last the last.
    ///
    /// Between the points the values are interpolated linearly and integrated exactly: ψ(i) = ∫L di.
    /// The points of the result lie on this integral, so close that the slope changes by at most 2 %
    /// from one segment to the next. The incremental value of the result is constant on a segment, so a
    /// small ripple around one point sees a value that is up to about 1 % off the table.
    ///
    /// Errors: [`Error::InvalidParameter`] for a table that does not increase in x or a value ≤ 0.
    pub fn from_incremental(x: &[f64], slope: &[f64]) -> Result<Self> {
        check_half_table("incremental values", x, slope)?;
        if slope.iter().any(|&k| k <= 0.0) {
            return invalid("the incremental inductance or capacitance must be > 0 everywhere");
        }
        let (mut xs, mut ys) = (vec![0.0], vec![0.0]);
        let mut push = |x: f64, y: f64| {
            xs.push(x);
            ys.push(y);
        };
        let mut y = 0.0;
        if x[0] > 0.0 {
            y = slope[0] * x[0];
            push(x[0], y);
        }
        for (xw, kw) in x.windows(2).zip(slope.windows(2)) {
            let (dx, dk) = (xw[1] - xw[0], kw[1] - kw[0]);
            let ratio = (kw[1] / kw[0]).ln().abs();
            let n = (ratio / SLOPE_STEP).ceil().clamp(1.0, 500.0);
            for m in 1..=n as usize {
                let u = m as f64 / n;
                push(xw[0] + u * dx, y + dx * u * (kw[0] + 0.5 * u * dk));
            }
            y += 0.5 * dx * (kw[0] + kw[1]);
        }
        // One more point with the last slope, which then continues.
        let (xn, kn) = (x[x.len() - 1], slope[slope.len() - 1]);
        let dx = if xn > 0.0 { 0.01 * xn } else { 1.0 };
        push(xn + dx, y + kn * dx);
        Self::symmetric(&xs, &ys)
    }

    /// Characteristic from the apparent inductance L = ψ/i in H over the current in A (e.g. of a 2D
    /// field solution), or the apparent capacitance q/v in F over the voltage in V, for x ≥ 0 and
    /// symmetric to 0. The flux ψ = L·i is linear between the points. The value at 0 is not used:
    /// up to the first point above 0 its value holds.
    ///
    /// Errors: [`Error::InvalidParameter`] for a table that does not increase in x or without a point
    /// above 0, a value ≤ 0, or a value that falls faster than 1/x (then ψ would decrease).
    pub fn from_apparent(x: &[f64], value: &[f64]) -> Result<Self> {
        check_half_table("apparent values", x, value)?;
        if value.iter().any(|&k| k <= 0.0) {
            return invalid("the apparent inductance or capacitance must be > 0 everywhere");
        }
        let y: Vec<f64> = x.iter().zip(value).map(|(x, k)| x * k).collect();
        if y.windows(2).any(|w| w[1] <= w[0]) {
            return invalid(
                "the apparent inductance or capacitance falls faster than 1/x: the flux or charge \
                 would decrease. Is it the incremental value?",
            );
        }
        Self::symmetric(x, &y)
    }

    /// Characteristic of a softly saturating inductor from data-sheet values:
    /// L(i) = L_min + (L_0 − L_min)/cosh²(i/I_k), i.e. ψ(i) = L_min·i + (L_0 − L_min)·I_k·tanh(i/I_k),
    /// with I_k such that the incremental inductance has fallen by the fraction `drop` at `i_sat`.
    ///
    /// `l_0`: inductance without bias in H (> 0); `i_sat`: saturation current in A (> 0); `drop`:
    /// relative drop of the inductance that defines it (0 < drop < 1 − L_min/L_0; data sheets use 0.1 to
    /// 0.3); `l_min`: inductance of the saturated coil in H (0 < L_min < L_0), about that of the winding
    /// without core.
    ///
    /// This is a common shape, not the measured one: two data-sheet values do not say more. The
    /// table ends at 6·I_k, where L = L_min up to 3·10⁻⁵ of L_0 − L_min.
    ///
    /// Errors: [`Error::InvalidParameter`] for values outside these ranges.
    pub fn soft_saturation(l_0: f64, i_sat: f64, drop: f64, l_min: f64) -> Result<Self> {
        positive("inductance L_0", l_0, "H")?;
        positive("saturation current", i_sat, "A")?;
        positive("saturated inductance L_min", l_min, "H")?;
        if l_min >= l_0 {
            return invalid(format!(
                "the saturated inductance ({l_min} H) must be below the inductance without bias \
                 ({l_0} H)"
            ));
        }
        let left = ((1.0 - drop) * l_0 - l_min) / (l_0 - l_min);
        if !(drop > 0.0 && left > 0.0) {
            return invalid(format!(
                "the drop of the inductance at the saturation current must be > 0 and leave more than \
                 the saturated inductance, got {drop}"
            ));
        }
        let i_k = i_sat / left.sqrt().recip().acosh();
        let psi = |i: f64| l_min * i + (l_0 - l_min) * i_k * (i / i_k).tanh();
        Self::sampled(6.0 * i_k, |i| Ok(psi(i)))
    }

    /// Characteristic of an inductor from its design: `turns` turns (≥ 1) on the core `path` with the
    /// permeability roll-off `bias` ([`MagneticPath::inductance_at_current`]): ψ(i) = N·A_e·B(H(i)),
    /// calculated up to `i_max` in A (> 0), with more points where the inductance changes; above it the
    /// last slope continues, so `i_max` should lie above the largest current of the run.
    ///
    /// Errors: those of [`MagneticPath::inductance_at_current`]; [`Error::InvalidParameter`] for `i_max`.
    pub fn from_magnetic_path(
        path: &MagneticPath,
        turns: u32,
        bias: &PermeabilityBias,
        i_max: f64,
    ) -> Result<Self> {
        positive("largest current of the table", i_max, "A")?;
        let area = f64::from(turns) * path.a_e;
        Self::sampled(i_max, |i| {
            Ok(area * path.inductance_at_current(turns, bias, i)?.b)
        })
    }

    /// Characteristic of a class-2 ceramic capacitor: nominal capacitance `c_nominal` in F (> 0) and
    /// its `derating` over the DC bias (incremental capacitance, C(v)/C_nominal). Above the last
    /// voltage of the table its last value holds.
    ///
    /// Errors: those of [`DcBiasDerating::validate`]; [`Error::InvalidParameter`] for `c_nominal`.
    pub fn from_derating(c_nominal: f64, derating: &DcBiasDerating) -> Result<Self> {
        positive("nominal capacitance", c_nominal, "F")?;
        derating.validate()?;
        let c: Vec<f64> = derating.ratio.iter().map(|r| r * c_nominal).collect();
        Self::from_incremental(&derating.v, &c)
    }

    /// Symmetric table of `f`, whose slope is monotonic, from 0 to `x_max`: [`PARTS`] equal parts, halved
    /// until the slopes of both halves differ by at most half of [`SLOPE_STEP`].
    fn sampled(x_max: f64, f: impl Fn(f64) -> Result<f64>) -> Result<Self> {
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        let mut from = (0.0, f(0.0)?);
        for k in 1..=PARTS {
            let x = x_max * k as f64 / PARTS as f64;
            // Ends of the parts still to do, the nearest one last.
            let mut ends = vec![(x, f(x)?, HALVINGS)];
            while let Some((x, y, left)) = ends.pop() {
                let m = 0.5 * (from.0 + x);
                let y_m = f(m)?;
                let bend = ((y_m - from.1) / (y - y_m)).ln().abs();
                if left > 0 && bend > 0.5 * SLOPE_STEP {
                    ends.push((x, y, left - 1));
                    ends.push((m, y_m, left - 1));
                } else {
                    xs.extend([m, x]);
                    ys.extend([y_m, y]);
                    from = (x, y);
                }
            }
        }
        Self::symmetric(&xs, &ys)
    }

    /// Checks the ranges of the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let n = self.x.len();
        let increasing = |v: &[f64]| v.windows(2).all(|w| w[0] < w[1]);
        if !(2..=MAX_CURVE_POINTS).contains(&n) || self.y.len() != n {
            return invalid(format!(
                "a characteristic needs 2 to {MAX_CURVE_POINTS} points with one flux or charge each"
            ));
        }
        if !self.x.iter().chain(&self.y).all(|v| v.is_finite()) {
            return invalid("the points of a characteristic must be finite");
        }
        if !increasing(&self.x) || !increasing(&self.y) {
            return invalid(
                "current (or voltage) and flux (or charge) of a characteristic must both increase \
                 strictly: a saturated inductor keeps the inductance of its winding, a derated \
                 capacitor a part of its capacitance",
            );
        }
        if (0..n - 1).any(|s| !(self.slope(s).is_finite() && self.slope(s) > 0.0)) {
            return invalid("the points of a characteristic lie too close together");
        }
        Ok(())
    }

    /// Number of segments.
    pub(crate) fn segments(&self) -> usize {
        self.x.len() - 1
    }

    /// Segment that contains `x`; the outer segments reach to infinity.
    pub(crate) fn segment_at(&self, x: f64) -> usize {
        let k = self.x.partition_point(|&p| p <= x);
        k.saturating_sub(1).min(self.segments() - 1)
    }

    /// Range of x of segment `s`, infinite on the outer sides.
    pub(crate) fn range(&self, s: usize) -> (f64, f64) {
        let lo = if s == 0 { f64::NEG_INFINITY } else { self.x[s] };
        let hi = if s + 1 == self.segments() {
            f64::INFINITY
        } else {
            self.x[s + 1]
        };
        (lo, hi)
    }

    /// Slope of segment `s` in H or F.
    pub(crate) fn slope(&self, s: usize) -> f64 {
        (self.y[s + 1] - self.y[s]) / (self.x[s + 1] - self.x[s])
    }

    /// The x at which the line of segment `s` has the value y(`x`): the history of a step that ends
    /// in segment `s` (exactly `x` if it lies in this segment).
    pub(crate) fn history_on(&self, s: usize, x: f64) -> f64 {
        let from = self.segment_at(x);
        if from == s {
            return x;
        }
        // Sum of the pieces between the two segments, without cancellation of large values.
        let (ks, kx) = (self.slope(s), self.slope(from));
        if from < s {
            let inner = self.y[s] - self.y[from + 1];
            self.x[s] - (inner + kx * (self.x[from + 1] - x)) / ks
        } else {
            let inner = self.y[from] - self.y[s + 1];
            self.x[s + 1] + (inner + kx * (x - self.x[from])) / ks
        }
    }

    /// y at `x`: flux linkage in Wb at a current in A, or charge in C at a voltage in V.
    pub fn value(&self, x: f64) -> f64 {
        let s = self.segment_at(x);
        // From the nearer end, so that the points themselves come out exactly.
        let k = if x - self.x[s] <= self.x[s + 1] - x {
            s
        } else {
            s + 1
        };
        self.y[k] + self.slope(s) * (x - self.x[k])
    }

    /// x at the value `y`: the inverse of [`Self::value`].
    pub fn inverse(&self, y: f64) -> f64 {
        let k = self.y.partition_point(|&p| p <= y);
        let s = k.saturating_sub(1).min(self.segments() - 1);
        let k = if y - self.y[s] <= self.y[s + 1] - y {
            s
        } else {
            s + 1
        };
        self.x[k] + (y - self.y[k]) / self.slope(s)
    }

    /// Slope dy/dx at `x`: incremental inductance in H at a current in A, or incremental capacitance in
    /// F at a voltage in V (of the segment to the right at a point of the table).
    pub fn incremental(&self, x: f64) -> f64 {
        self.slope(self.segment_at(x))
    }

    /// Largest slope of the characteristic (H or F).
    pub fn largest_slope(&self) -> f64 {
        (0..self.segments())
            .map(|s| self.slope(s))
            .fold(0.0, f64::max)
    }

    /// Stored energy ∫ x′ dy from 0 to `x` in J (≥ 0): ∫ i dψ of an inductor, ∫ v dq of a capacitor.
    pub fn energy(&self, x: f64) -> f64 {
        let (lo, hi) = (x.min(0.0), x.max(0.0));
        let (from, to) = (self.segment_at(lo), self.segment_at(hi));
        // ∫ x′·k dx′ over each segment, of the same sign on one side of 0.
        let sum: f64 = (from..=to)
            .map(|s| {
                let (a, b) = self.range(s);
                let (a, b) = (a.max(lo), b.min(hi));
                0.5 * self.slope(s) * (b - a) * (b + a)
            })
            .sum();
        sum.abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * b.abs().max(1e-300), "{a} != {b}");
    }

    /// The inductance without current does not depend on how far the table reaches: an ungapped ferrite
    /// toroid that saturates at 1/50 of its end has L = µ0·µr·N²·A_e/l_e at 0.
    #[test]
    fn a_long_table_resolves_an_early_knee() {
        let path = MagneticPath {
            a_e: 1e-4,
            l_e: 0.06,
            mu_r: 2000.0,
            l_g: 0.0,
            fringing_window: None,
        };
        let bias = PermeabilityBias::from_saturation(path.mu_r, 0.4).unwrap();
        let l_0 = 4e-7 * std::f64::consts::PI * path.mu_r * 400.0 * path.a_e / path.l_e;
        for i_max in [1.0, 25.0, 400.0] {
            let c = ReactiveCurve::from_magnetic_path(&path, 20, &bias, i_max).unwrap();
            close(c.incremental(0.0), l_0, 0.01);
            assert!(c.x.len() < 3000, "{} points", c.x.len());
            // Between the points the flux is that of the formula.
            for k in 1..400 {
                let i = i_max * f64::from(k) / 400.0;
                let b = path.inductance_at_current(20, &bias, i).unwrap().b;
                close(c.value(i), 20.0 * path.a_e * b, 1e-3);
            }
        }
    }

    /// Hand-made table: slopes 2, 1 and 0.5 (three segments on each side of 0).
    fn knee() -> ReactiveCurve {
        ReactiveCurve::symmetric(&[1.0, 2.0, 4.0], &[2.0, 3.0, 4.0]).unwrap()
    }

    #[test]
    fn values_slopes_and_inverse_of_a_hand_made_table() {
        let c = knee();
        // 0 is no point: one segment from −1 to 1.
        assert_eq!(c.x, vec![-4.0, -2.0, -1.0, 1.0, 2.0, 4.0]);
        for (x, y, k) in [
            (0.0, 0.0, 2.0),
            (0.5, 1.0, 2.0),
            (1.5, 2.5, 1.0),
            (3.0, 3.5, 0.5),
            (10.0, 7.0, 0.5),
            (-10.0, -7.0, 0.5),
        ] {
            close(c.value(x), y, 1e-15);
            close(c.incremental(x), k, 1e-15);
            assert!((c.inverse(y) - x).abs() < 1e-15 * (1.0 + x.abs()));
        }
        close(c.largest_slope(), 2.0, 1e-15);
        // ∫ i dψ to 3: 2·½ + 1·(4 − 1)/2 + 0.5·(9 − 4)/2.
        close(c.energy(3.0), 1.0 + 1.5 + 1.25, 1e-15);
        close(c.energy(-3.0), c.energy(3.0), 1e-15);
        assert_eq!(c.energy(0.0), 0.0);
    }

    #[test]
    fn a_step_history_lies_on_the_line_of_the_new_segment() {
        let c = knee();
        for x in [-7.0, -1.5, 0.3, 1.7, 9.0] {
            for s in 0..c.segments() {
                let h = c.history_on(s, x);
                // y_s + k·(h − x_s) = y(x).
                let y = c.y[s] + c.slope(s) * (h - c.x[s]);
                assert!((y - c.value(x)).abs() < 1e-13, "x {x}, s {s}");
            }
            assert_eq!(c.history_on(c.segment_at(x), x), x);
        }
    }

    #[test]
    fn incremental_table_integrates_exactly() {
        // C(v) falls linearly from 10 µF to 2 µF over 50 V: q(50 V) = 300 µC,
        // q(v) = 10·v − 0.08·v² µC.
        let c = ReactiveCurve::from_incremental(&[0.0, 50.0], &[10e-6, 2e-6]).unwrap();
        close(c.value(50.0), 300e-6, 1e-12);
        for v in [5.0, 20.0, 33.0] {
            close(c.value(v), 1e-6 * (10.0 * v - 0.08 * v * v), 1e-4);
        }
        close(c.incremental(25.0), 6e-6, 0.02);
        close(c.incremental(80.0), 2e-6, 1e-9);
        // Energy ∫ v·C(v) dv = 10·v²/2 − 0.16·v³/3 (µJ).
        close(
            c.energy(50.0),
            1e-6 * (12500.0 - 0.16 * 125000.0 / 3.0),
            1e-3,
        );
        // A table that starts above 0 holds its first value down to 0.
        let c = ReactiveCurve::from_incremental(&[10.0, 20.0], &[4e-6, 4e-6]).unwrap();
        close(c.value(10.0), 40e-6, 1e-12);
    }

    #[test]
    fn apparent_and_incremental_values_are_told_apart() {
        // ψ/i given: L = 100 µH up to 10 A, 60 µH at 20 A: ψ = 1 mWb and 1.2 mWb.
        let c = ReactiveCurve::from_apparent(&[0.0, 10.0, 20.0], &[1e-4, 1e-4, 6e-5]).unwrap();
        close(c.value(20.0), 1.2e-3, 1e-12);
        close(c.incremental(15.0), 2e-5, 1e-9);
        assert!(ReactiveCurve::from_apparent(&[10.0, 20.0], &[1e-4, 4e-5]).is_err());
    }

    #[test]
    fn soft_saturation_meets_its_data_sheet_values() {
        let c = ReactiveCurve::soft_saturation(10e-6, 30.0, 0.3, 1e-6).unwrap();
        close(c.incremental(1e-9), 10e-6, 2e-3);
        close(c.incremental(30.0), 7e-6, 0.02);
        close(c.incremental(1e4), 1e-6, 1e-3);
        assert!(ReactiveCurve::soft_saturation(10e-6, 30.0, 0.95, 1e-6).is_err());
        assert!(ReactiveCurve::soft_saturation(10e-6, 30.0, 0.3, 11e-6).is_err());
    }

    /// Ferrite core with a gap, B = B_sat-like roll-off: N·A_e·B(H) with N·i = H·l_core + B·l_g/µ0.
    #[test]
    fn curve_of_a_core_with_turns_and_gap() {
        let path = MagneticPath {
            a_e: 100e-6,
            l_e: 80e-3,
            mu_r: 2000.0,
            l_g: 0.5e-3,
            fringing_window: None,
        };
        let bias = PermeabilityBias::Table {
            h: vec![0.0, 100.0, 300.0, 1000.0],
            ratio: vec![1.0, 0.8, 0.2, 0.01],
        };
        let c = ReactiveCurve::from_magnetic_path(&path, 20, &bias, 40.0).unwrap();
        let mu_0 = 4e-7 * std::f64::consts::PI;
        for i in [1.0, 10.0, 25.0, 40.0] {
            let b = c.value(i) / (20.0 * path.a_e);
            // Ampère's law gives H from B, the table of µ(H) then B from H: ∫ µ dH.
            let h = (20.0 * i - b * path.l_g / mu_0) / (path.l_e - path.l_g);
            let (n, mut sum) = (20_000, 0.0);
            for k in 0..n {
                sum += bias.ratio(h * (f64::from(k) + 0.5) / f64::from(n));
            }
            close(b, mu_0 * path.mu_r * h * sum / f64::from(n), 1e-3);
        }
        // Without current the gap sets the inductance: N²/(l_core/(µ0·µr·A) + l_g/(µ0·A)).
        let l_0 = 400.0 * mu_0 * path.a_e / ((path.l_e - path.l_g) / path.mu_r + path.l_g);
        close(c.incremental(0.1), l_0, 1e-2);
    }

    #[test]
    fn bad_tables_are_refused() {
        for (x, y) in [
            (vec![0.0], vec![0.0]),
            (vec![0.0, 1.0], vec![0.0, 0.0]),
            (vec![0.0, 0.0], vec![0.0, 1.0]),
            (vec![0.0, 1.0], vec![0.0, f64::NAN]),
            (vec![0.0, 1.0], vec![0.0]),
        ] {
            assert!(ReactiveCurve::new(x, y).is_err());
        }
        assert!(ReactiveCurve::symmetric(&[0.0, 1.0], &[0.5, 1.0]).is_err());
        assert!(ReactiveCurve::symmetric(&[-1.0, 1.0], &[-1.0, 1.0]).is_err());
        assert!(ReactiveCurve::from_incremental(&[0.0, 1.0], &[1.0, 0.0]).is_err());
        assert!(ReactiveCurve::from_incremental(&[], &[]).is_err());
    }
}
