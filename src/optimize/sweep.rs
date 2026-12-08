//! Full-grid parameter sweeps and Pareto fronts.

use serde::{Deserialize, Serialize};

use super::{check_evaluation, Control, Evaluation, EvaluationRecord, OptimizeProgress};
use crate::{Error, Result};

/// Largest number of grid points [`grid_sweep`] evaluates (count).
pub const MAX_SWEEP_POINTS: usize = 1_000_000;

/// Largest number of axes of [`grid_sweep`] (count).
const MAX_AXES: usize = 3;

/// Spacing of the values of a [`SweepAxis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Spacing {
    /// Equal steps: x_k = lower + k·(upper − lower)/(points − 1).
    #[default]
    Linear,
    /// Equal ratios: x_k = lower·(upper/lower)^(k/(points − 1)); needs lower > 0.
    Log,
}

/// One axis of a grid sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepAxis {
    /// Name for reports (e.g. "f_sw"); not used by the sweep.
    pub name: String,
    /// First value in the axis' unit (finite; > 0 for [`Spacing::Log`]).
    pub lower: f64,
    /// Last value in the axis' unit (finite, ≥ `lower`).
    pub upper: f64,
    /// Number of values (count, ≥ 1; 1 gives `lower` only).
    pub points: usize,
    /// Linear or logarithmic spacing.
    pub spacing: Spacing,
    /// Round the values to integers (part count, turns) and drop repeated values.
    pub integer: bool,
}

impl SweepAxis {
    /// Axis with `points` values from `lower` to `upper` (axis' unit), not integer.
    pub fn new(name: &str, lower: f64, upper: f64, points: usize, spacing: Spacing) -> Self {
        SweepAxis {
            name: name.to_string(),
            lower,
            upper,
            points,
            spacing,
            integer: false,
        }
    }

    /// Checks finite bounds with lower ≤ upper, lower > 0 for log spacing, points ≥ 1 and,
    /// for an integer axis, at least one integer in [lower, upper].
    pub fn validate(&self) -> Result<()> {
        let bad = |why: &str| {
            Err(Error::InvalidParameter(format!(
                "sweep axis '{}': {why} (lower = {}, upper = {}, points = {})",
                self.name, self.lower, self.upper, self.points
            )))
        };
        if !(self.lower.is_finite() && self.upper.is_finite() && self.lower <= self.upper) {
            return bad("bounds must be finite with lower <= upper");
        }
        if self.points == 0 {
            return bad("points must be >= 1");
        }
        if self.spacing == Spacing::Log && self.lower <= 0.0 {
            return bad("log spacing needs lower > 0");
        }
        if self.integer && self.lower.ceil() > self.upper.floor() {
            return bad("no integer in [lower, upper]");
        }
        Ok(())
    }

    /// The axis values in its unit, ascending (after rounding and de-duplication for an
    /// integer axis; an integer value is kept inside [lower, upper]).
    pub fn values(&self) -> Result<Vec<f64>> {
        self.validate()?;
        let n = self.points;
        let mut values: Vec<f64> = (0..n)
            .map(|k| {
                if n == 1 {
                    return self.lower;
                }
                let t = k as f64 / (n - 1) as f64;
                let v = match self.spacing {
                    Spacing::Linear => self.lower + t * (self.upper - self.lower),
                    Spacing::Log => self.lower * (self.upper / self.lower).powf(t),
                };
                // Hit the end points exactly despite rounding.
                if k == n - 1 {
                    self.upper
                } else {
                    v.clamp(self.lower, self.upper)
                }
            })
            .collect();
        if self.integer {
            let (lo, hi) = (self.lower.ceil(), self.upper.floor());
            for v in values.iter_mut() {
                *v = v.round().clamp(lo, hi);
            }
            values.dedup();
        }
        Ok(values)
    }
}

/// Result of [`grid_sweep`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepResult {
    /// Values of each axis in its unit, in axis order.
    pub axis_values: Vec<Vec<f64>>,
    /// All grid points in row-major order (last axis fastest): point index
    /// = Σ_k i_k · Π_{j>k} len(axis_values\[j\]). Failed evaluations are included with `error`.
    pub points: Vec<EvaluationRecord>,
}

impl SweepResult {
    /// Number of failed evaluations (count).
    pub fn failed(&self) -> usize {
        self.points
            .iter()
            .filter(|p| p.evaluation.is_none())
            .count()
    }

    /// Pareto front (both minimised) of objectives `a` and `b` over the successful, feasible
    /// points, as indices into [`SweepResult::points`] ordered by ascending objective `a`; see
    /// [`pareto_front`]. Points with fewer objectives than needed are skipped.
    pub fn pareto_front(&self, a: usize, b: usize) -> Vec<usize> {
        let pairs: Vec<(f64, f64)> = self
            .points
            .iter()
            .map(|p| match &p.evaluation {
                Some(ev) if p.feasible && ev.objectives.len() > a.max(b) => {
                    (ev.objectives[a], ev.objectives[b])
                }
                _ => (f64::NAN, f64::NAN),
            })
            .collect();
        pareto_front(&pairs)
    }
}

/// Evaluates `objective` on the full grid of 1 to 3 `axes` (row-major, last axis fastest) and
/// records every point, including failed ones (objective error or non-finite values).
///
/// `objective` receives one value per axis (axis' unit, axis order). `observer` is called after
/// every point; [`Control::Stop`] ends the sweep with [`Error::Cancelled`].
///
/// Errors: [`Error::InvalidParameter`] for no or more than 3 axes, an invalid axis or more than
/// [`MAX_SWEEP_POINTS`] points; [`Error::Cancelled`].
pub fn grid_sweep(
    axes: &[SweepAxis],
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    observer: &mut dyn FnMut(OptimizeProgress) -> Control,
) -> Result<SweepResult> {
    check_axis_count(axes.len())?;
    let axis_values: Vec<Vec<f64>> = axes.iter().map(SweepAxis::values).collect::<Result<_>>()?;
    grid_sweep_values(&axis_values, objective, observer)
}

fn check_axis_count(n: usize) -> Result<()> {
    if n == 0 || n > MAX_AXES {
        return Err(Error::InvalidParameter(format!(
            "grid_sweep: {n} axes, needs 1 to {MAX_AXES}"
        )));
    }
    Ok(())
}

/// [`grid_sweep`] over explicit axis values: evaluates `objective` on the full grid of the 1 to
/// 3 value lists `axis_values` (each in its axis' unit, run in the given order, row-major with
/// the last axis fastest) and records every point, including failed ones.
/// [`SweepResult::axis_values`] is a copy of `axis_values`.
///
/// Errors: [`Error::InvalidParameter`] for no or more than 3 axes, an empty axis, a non-finite
/// value or more than [`MAX_SWEEP_POINTS`] points; [`Error::Cancelled`] when `observer` returns
/// [`Control::Stop`].
pub fn grid_sweep_values(
    axis_values: &[Vec<f64>],
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    observer: &mut dyn FnMut(OptimizeProgress) -> Control,
) -> Result<SweepResult> {
    check_axis_count(axis_values.len())?;
    for (k, values) in axis_values.iter().enumerate() {
        if values.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "grid_sweep: axis {k} has no values"
            )));
        }
        if let Some(v) = values.iter().find(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "grid_sweep: axis {k} has the non-finite value {v}"
            )));
        }
    }
    let axes = axis_values.len();
    let total = axis_values
        .iter()
        .try_fold(1usize, |acc, v| acc.checked_mul(v.len()))
        .filter(|&t| t <= MAX_SWEEP_POINTS)
        .ok_or_else(|| {
            Error::InvalidParameter(format!(
                "grid_sweep: more than {MAX_SWEEP_POINTS} grid points"
            ))
        })?;
    let mut points = Vec::with_capacity(total);
    let mut failed = 0;
    let mut digit = vec![0usize; axes];
    let mut x = vec![0.0; axes];
    for _ in 0..total {
        for (k, values) in axis_values.iter().enumerate() {
            x[k] = values[digit[k]];
        }
        let record = match objective(&x) {
            Err(e) => EvaluationRecord {
                x: x.clone(),
                evaluation: None,
                error: Some(e.to_string()),
                feasible: false,
            },
            Ok(ev) => match check_evaluation(&ev, 0) {
                Err(msg) => EvaluationRecord {
                    x: x.clone(),
                    evaluation: None,
                    error: Some(msg),
                    feasible: false,
                },
                Ok(()) => EvaluationRecord {
                    x: x.clone(),
                    feasible: ev.is_feasible(),
                    evaluation: Some(ev),
                    error: None,
                },
            },
        };
        if record.evaluation.is_none() {
            failed += 1;
        }
        points.push(record);
        let progress = OptimizeProgress {
            evaluations: points.len(),
            total: Some(total),
            failed,
            best_merit: None,
        };
        if observer(progress) == Control::Stop {
            return Err(Error::Cancelled);
        }
        for k in (0..digit.len()).rev() {
            digit[k] += 1;
            if digit[k] < axis_values[k].len() {
                break;
            }
            digit[k] = 0;
        }
    }
    Ok(SweepResult {
        axis_values: axis_values.to_vec(),
        points,
    })
}

/// Pareto front of two minimised objectives: the indices of the points (f_a, f_b) that no other
/// point dominates. q dominates p when q_a ≤ p_a and q_b ≤ p_b with at least one strict
/// inequality (Deb, Multi-Objective Optimization using Evolutionary Algorithms, 2001, def.
/// 2.4); exact duplicates of a front point are all kept. Pairs with a non-finite value are
/// ignored. Result ordered by ascending f_a, then ascending index.
///
/// Sort-and-scan, O(N log N) (Kung, Luccio & Preparata, J. ACM 22 (1975) 469–476).
pub fn pareto_front(points: &[(f64, f64)]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.len())
        .filter(|&i| points[i].0.is_finite() && points[i].1.is_finite())
        .collect();
    order.sort_by(|&i, &j| {
        points[i]
            .0
            .total_cmp(&points[j].0)
            .then(points[i].1.total_cmp(&points[j].1))
            .then(i.cmp(&j))
    });
    let mut front = Vec::new();
    // Smallest f_b among the points scanned so far, and the f_a of the first point with it.
    let mut min_b = f64::INFINITY;
    let mut a_at_min = f64::INFINITY;
    for i in order {
        let (a, b) = points[i];
        let dominated = min_b < b || (min_b == b && a_at_min < a);
        if !dominated {
            front.push(i);
        }
        if b < min_b {
            min_b = b;
            a_at_min = a;
        }
    }
    front
}
