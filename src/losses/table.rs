//! Switching-energy lookup tables E(I, V, T_j) from datasheet curves.
//!
//! A table holds energies on a rectilinear grid of switched current I (A), blocking voltage
//! V (V) and junction temperature T_j (°C). Between grid points the energy is interpolated
//! trilinearly, i.e. linearly along each axis in turn (Press et al., *Numerical Recipes*, 3rd ed.,
//! 2007, section 3.6 "Interpolation on a grid in multidimensions", eq. 3.6.5 for the bilinear
//! case, applied once more along the third axis):
//!
//! ```text
//! w_a = (a − a_k) / (a_{k+1} − a_k)                      for a ∈ {I, V, T_j}
//! E   = Σ over the 8 cell corners of  E_corner · Π_a (w_a or 1 − w_a)
//! ```
//!
//! An axis with a single grid point makes the energy independent of that quantity, so a table
//! with one temperature is plain bilinear interpolation over (I, V), as in most datasheets
//! (E vs. I_C at one V_CC and two T_j).
//!
//! **Extrapolation** is clamped: outside the grid the value at the nearest boundary is used and
//! the axis is flagged in [`Extrapolation`]. Consequence: below the smallest tabulated current
//! the energy stays at its boundary value instead of falling to 0; add a point at I = 0 with
//! E = 0 when the datasheet curve starts at the origin. Above the largest tabulated current
//! (and temperature) the energy keeps rising in reality, so a clamped value there is a lower
//! bound, not a conservative estimate. Callers must surface [`Extrapolation::any`] to the user
//! as a warning.
//!
//! Grid points are reproduced exactly: at a grid coordinate the interpolation weight is exactly
//! 0 or 1 in IEEE arithmetic, so no rounding enters.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Which axes were clamped to the table boundary (extrapolation) during a lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Extrapolation {
    /// The current was outside `[currents[0], currents[last]]`.
    pub current: bool,
    /// The voltage was outside `[voltages[0], voltages[last]]`.
    pub voltage: bool,
    /// The junction temperature was outside `[temperatures[0], temperatures[last]]`.
    pub t_j: bool,
}

impl Extrapolation {
    /// `true` when any axis was clamped, i.e. the result is an extrapolation and should be
    /// shown to the user as a warning.
    pub fn any(&self) -> bool {
        self.current || self.voltage || self.t_j
    }
}

/// Result of a table lookup: an interpolated value and the extrapolation warning flags.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TableValue {
    /// Interpolated value; the unit is stated by the method that returns it (J for
    /// [`SwitchingEnergyTable::energy`], W for [`SwitchingEnergyTable::switching_loss`]).
    pub value: f64,
    /// Axes clamped to the table boundary.
    pub extrapolated: Extrapolation,
}

/// Switching energy E(I, V, T_j) on a rectilinear grid.
///
/// Storage order of `energies`: current varies fastest, then voltage, then temperature:
/// `energies[(k_t · n_v + k_v) · n_i + k_i]` belongs to
/// `(currents[k_i], voltages[k_v], temperatures[k_t])`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchingEnergyTable {
    /// Current grid in A. Strictly increasing, at least one point, finite.
    pub currents: Vec<f64>,
    /// Voltage grid in V. Strictly increasing, at least one point, finite.
    pub voltages: Vec<f64>,
    /// Junction-temperature grid in °C. Strictly increasing, at least one point, finite.
    pub temperatures: Vec<f64>,
    /// Energies in J, `currents.len() · voltages.len() · temperatures.len()` values in the
    /// storage order above. Each value finite and ≥ 0.
    pub energies: Vec<f64>,
}

fn validate_axis(name: &str, axis: &[f64]) -> Result<()> {
    if axis.is_empty() {
        return Err(Error::InvalidParameter(format!(
            "{name} must have at least one grid point"
        )));
    }
    if let Some(x) = axis.iter().find(|x| !x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "{name} must be finite, got {x}"
        )));
    }
    if axis.windows(2).any(|w| w[1] <= w[0]) {
        return Err(Error::InvalidParameter(format!(
            "{name} must be strictly increasing"
        )));
    }
    Ok(())
}

/// Position of `x` on `axis`: lower and upper index, weight of the upper point in [0, 1], and
/// whether `x` was clamped. The axis is validated (non-empty, strictly increasing).
fn locate(axis: &[f64], x: f64) -> (usize, usize, f64, bool) {
    let n = axis.len();
    if n == 1 {
        return (0, 0, 0.0, x != axis[0]);
    }
    if x <= axis[0] {
        return (0, 1, 0.0, x < axis[0]);
    }
    if x >= axis[n - 1] {
        return (n - 2, n - 1, 1.0, x > axis[n - 1]);
    }
    // axis[0] < x < axis[n−1]: the count of points ≤ x is in 1..n−1.
    let k = axis.partition_point(|&a| a <= x) - 1;
    let w = (x - axis[k]) / (axis[k + 1] - axis[k]);
    (k, k + 1, w, false)
}

/// Linear interpolation `a·(1 − w) + b·w`; exact for w = 0 and w = 1.
fn lerp(a: f64, b: f64, w: f64) -> f64 {
    a * (1.0 - w) + b * w
}

impl SwitchingEnergyTable {
    /// Builds and validates a table. Units: `currents` in A, `voltages` in V, `temperatures`
    /// in °C, `energies` in J (storage order: see the type documentation).
    pub fn new(
        currents: Vec<f64>,
        voltages: Vec<f64>,
        temperatures: Vec<f64>,
        energies: Vec<f64>,
    ) -> Result<Self> {
        let t = Self {
            currents,
            voltages,
            temperatures,
            energies,
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        validate_axis("currents", &self.currents)?;
        validate_axis("voltages", &self.voltages)?;
        validate_axis("temperatures", &self.temperatures)?;
        let n = self
            .currents
            .len()
            .checked_mul(self.voltages.len())
            .and_then(|x| x.checked_mul(self.temperatures.len()))
            .ok_or_else(|| Error::InvalidParameter("table grid too large".into()))?;
        if self.energies.len() != n {
            return Err(Error::InvalidParameter(format!(
                "energies must have {n} values (currents × voltages × temperatures), got {}",
                self.energies.len()
            )));
        }
        if let Some(e) = self
            .energies
            .iter()
            .find(|e| !(e.is_finite() && **e >= 0.0))
        {
            return Err(Error::InvalidParameter(format!(
                "energies must be finite and ≥ 0, got {e}"
            )));
        }
        Ok(())
    }

    fn at(&self, k_i: usize, k_v: usize, k_t: usize) -> f64 {
        self.energies[(k_t * self.voltages.len() + k_v) * self.currents.len() + k_i]
    }

    /// Switching energy in J at switched current `i` in A, voltage `v` in V and junction
    /// temperature `t_j` in °C, trilinearly interpolated with clamped extrapolation.
    ///
    /// Errors when the table is invalid or an input is not finite.
    pub fn energy(&self, i: f64, v: f64, t_j: f64) -> Result<TableValue> {
        self.validate()?;
        for (name, x) in [("i", i), ("v", v), ("t_j", t_j)] {
            if !x.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "{name} must be finite, got {x}"
                )));
            }
        }
        let (i0, i1, wi, ci) = locate(&self.currents, i);
        let (v0, v1, wv, cv) = locate(&self.voltages, v);
        let (t0, t1, wt, ct) = locate(&self.temperatures, t_j);
        let along_i = |kv, kt| lerp(self.at(i0, kv, kt), self.at(i1, kv, kt), wi);
        let along_v = |kt| lerp(along_i(v0, kt), along_i(v1, kt), wv);
        let value = lerp(along_v(t0), along_v(t1), wt);
        if !value.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "table interpolation is not finite at i = {i} A, v = {v} V, t_j = {t_j} °C"
            )));
        }
        Ok(TableValue {
            value,
            extrapolated: Extrapolation {
                current: ci,
                voltage: cv,
                t_j: ct,
            },
        })
    }

    /// Switching loss in W: `f_sw · E(i, v, t_j)` with `i` in A, `v` in V, `f_sw` in Hz (≥ 0)
    /// and `t_j` in °C. Argument order as in [`super::IgbtParams::switching_loss`]. The
    /// extrapolation flags are those of [`Self::energy`].
    pub fn switching_loss(&self, i: f64, v: f64, f_sw: f64, t_j: f64) -> Result<TableValue> {
        if !(f_sw.is_finite() && f_sw >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "f_sw must be finite and ≥ 0, got {f_sw}"
            )));
        }
        let e = self.energy(i, v, t_j)?;
        let value = e.value * f_sw;
        if !value.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "switching loss overflowed at f_sw = {f_sw} Hz"
            )));
        }
        Ok(TableValue { value, ..e })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generic example table (`example-igbt` E_on+E_off): 3 currents × 2 voltages × 2 T_j.
    fn table() -> SwitchingEnergyTable {
        SwitchingEnergyTable::new(
            vec![0.0, 50.0, 100.0],
            vec![300.0, 600.0],
            vec![25.0, 125.0],
            vec![
                // T_j = 25 °C: V = 300 V, then V = 600 V
                0.0, 1.0e-3, 2.4e-3, //
                0.0, 2.0e-3, 4.6e-3, //
                // T_j = 125 °C
                0.0, 1.3e-3, 3.0e-3, //
                0.0, 2.6e-3, 5.9e-3,
            ],
        )
        .unwrap()
    }

    #[test]
    fn reproduces_grid_points_exactly() {
        let t = table();
        for (k_t, &tj) in t.temperatures.iter().enumerate() {
            for (k_v, &v) in t.voltages.iter().enumerate() {
                for (k_i, &i) in t.currents.iter().enumerate() {
                    let r = t.energy(i, v, tj).unwrap();
                    assert_eq!(r.value, t.energies[(k_t * 2 + k_v) * 3 + k_i]);
                    assert!(!r.extrapolated.any());
                }
            }
        }
    }

    #[test]
    fn midpoint_is_mean_of_corners() {
        // Cell i ∈ [50, 100], v ∈ [300, 600], T ∈ [25, 125]; centre = mean of the 8 corners:
        // (1.0 + 2.4 + 2.0 + 4.6 + 1.3 + 3.0 + 2.6 + 5.9) mJ / 8 = 22.8 mJ / 8 = 2.85 mJ.
        let r = table().energy(75.0, 450.0, 75.0).unwrap();
        assert!((r.value - 2.85e-3).abs() < 1e-15);
        assert!(!r.extrapolated.any());
    }

    #[test]
    fn clamps_and_flags_each_axis() {
        let t = table();
        let r = t.energy(150.0, 600.0, 125.0).unwrap();
        assert_eq!(r.value, 5.9e-3);
        assert_eq!(
            r.extrapolated,
            Extrapolation {
                current: true,
                voltage: false,
                t_j: false
            }
        );
        let r = t.energy(100.0, 100.0, 125.0).unwrap();
        assert_eq!(r.value, 3.0e-3);
        assert!(r.extrapolated.voltage && !r.extrapolated.current);
        let r = t.energy(100.0, 600.0, 175.0).unwrap();
        assert_eq!(r.value, 5.9e-3);
        assert!(r.extrapolated.t_j && r.extrapolated.any());
    }

    #[test]
    fn rejects_invalid_tables_and_inputs() {
        let ok = table();
        assert!(ok.energy(f64::NAN, 300.0, 25.0).is_err());
        assert!(ok.switching_loss(10.0, 300.0, -1.0, 25.0).is_err());
        let mut bad = ok.clone();
        bad.energies.pop();
        assert!(bad.energy(10.0, 300.0, 25.0).is_err());
        let mut bad = ok.clone();
        bad.voltages = vec![600.0, 300.0];
        assert!(bad.validate().is_err());
        let mut bad = ok.clone();
        bad.energies[0] = -1.0;
        assert!(bad.validate().is_err());
        assert!(SwitchingEnergyTable::new(vec![], vec![1.0], vec![1.0], vec![]).is_err());
    }
}
