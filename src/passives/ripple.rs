//! Charge swing of a periodic piecewise-linear current: the output-capacitor sizing of the
//! converter operating points (`output_capacitance`, `output_voltage_ripple`).
//!
//! The capacitor carries the AC part of the current that charges it, i_C = i − ⟨i⟩ (the load
//! takes the mean). Its voltage swing is ΔV = ΔQ/C with the peak-to-peak charge
//! ΔQ = max Q − min Q of Q(t) = ∫₀^t i_C dτ (Erickson & Maksimović, *Fundamentals of Power
//! Electronics*, 3rd ed., ch. 2, capacitor voltage ripple). [`CapacitorCurrent`] adds a constant
//! series resistance (ESR); the series inductance (ESL) is neglected.
//! For a linear segment Q is a parabola: its extremum lies at the zero crossing of i_C inside
//! the segment, so the extrema are found exactly.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Current of a filter capacitor over one period of its ripple, piecewise linear: the AC part
/// `i_C = i − ⟨i⟩` of the current into its node while the load takes the mean. The current does
/// not depend on the ESR (the ripple voltage is small against the DC voltage).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapacitorCurrent {
    /// Corner times in s, non-decreasing over one period; an equal pair is a jump.
    pub t: Vec<f64>,
    /// Capacitor current in A at `t` (positive = charging, mean 0).
    pub i: Vec<f64>,
}

impl CapacitorCurrent {
    /// From the corner `points` (t in s, i in A) of the current into the capacitor node, as
    /// for [`charge_swing`]. A current that is flat within the round-off of its mean
    /// (16·ε·max|i|) gives exactly 0 A.
    pub(crate) fn new(points: &[(f64, f64)]) -> Result<Self> {
        let (_, mean) = period_and_mean(points)?;
        let i_max = points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
        let round_off = 16.0 * f64::EPSILON * i_max;
        let flat = points.iter().all(|p| (p.1 - mean).abs() <= round_off);
        let i: Vec<f64> = points
            .iter()
            .map(|p| if flat { 0.0 } else { p.1 - mean })
            .collect();
        if i.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite("capacitor current (A)".into()));
        }
        Ok(Self {
            t: points.iter().map(|p| p.0).collect(),
            i,
        })
    }

    /// Period in s.
    fn period(&self) -> Result<f64> {
        let points: Vec<_> = self.t.iter().copied().zip(self.i.iter().copied()).collect();
        if self.t.len() != self.i.len() {
            return Err(Error::InvalidParameter(
                "capacitor current: t and i have different lengths".into(),
            ));
        }
        Ok(period_and_mean(&points)?.0)
    }

    /// RMS current in A over the period, exact: a linear segment from a to b has the mean
    /// square (a² + a·b + b²)/3 (Erickson & Maksimović, 3rd ed., app. A).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid corner points, [`Error::NonFinite`] on overflow.
    pub fn i_rms(&self) -> Result<f64> {
        let period = self.period()?;
        let ms: f64 = (1..self.t.len())
            .map(|k| {
                let (a, b) = (self.i[k - 1], self.i[k]);
                (self.t[k] - self.t[k - 1]) / period * (a * a + a * b + b * b) / 3.0
            })
            .sum();
        super::finite("capacitor RMS current (A)", ms.max(0.0).sqrt())
    }

    /// Loss `ESR·I_rms²` in W in the equivalent series resistance `esr` in Ω (finite, ≥ 0),
    /// taken as constant over frequency.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid `esr`; as [`Self::i_rms`].
    pub fn esr_loss(&self, esr: f64) -> Result<f64> {
        esr_loss(self.i_rms()?, esr)
    }

    /// Peak-to-peak voltage ripple in V of the capacitance `c` in F (finite, > 0) in series
    /// with `esr` in Ω (finite, ≥ 0): the range of `v(t) = ESR·i_C(t) + (1/C)·∫i_C dt`. Exact
    /// for the piecewise-linear current: on a segment of length Δt from a to b, v is a
    /// parabola with its vertex at the fraction `s = −a/(b − a) − ESR·C/Δt`, and the corners
    /// (both sides of a jump) are the other candidates. For `esr = 0` it is ΔQ/C. The series
    /// inductance (ESL) is neglected.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid `c`, `esr` or corner points;
    /// [`Error::NonFinite`] on overflow.
    pub fn voltage_ripple(&self, c: f64, esr: f64) -> Result<f64> {
        super::check_positive("output capacitance (F)", c)?;
        check_esr(esr)?;
        self.period()?;
        let (mut q, mut lo, mut hi) = (0.0_f64, f64::INFINITY, f64::NEG_INFINITY);
        let mut see = |v: f64| {
            lo = lo.min(v);
            hi = hi.max(v);
        };
        for k in 1..self.t.len() {
            let dt = self.t[k] - self.t[k - 1];
            let (a, b) = (self.i[k - 1], self.i[k]);
            see(esr * a + q / c);
            if dt > 0.0 && a != b {
                let s = -a / (b - a) - esr * c / dt;
                if s > 0.0 && s < 1.0 {
                    let i_s = a + (b - a) * s;
                    see(esr * i_s + (q + 0.5 * (a + i_s) * s * dt) / c);
                }
            }
            q += 0.5 * (a + b) * dt;
            see(esr * b + q / c);
        }
        super::finite("output voltage ripple (V)", hi - lo)
    }
}

/// Loss `ESR·I_rms²` in W of a capacitor with the RMS current `i_rms` in A (finite, ≥ 0), e.g.
/// from a simulated waveform, in the equivalent series resistance `esr` in Ω (finite, ≥ 0).
///
/// # Errors
///
/// [`Error::InvalidParameter`] for an invalid input, [`Error::NonFinite`] on overflow.
pub fn esr_loss(i_rms: f64, esr: f64) -> Result<f64> {
    check_esr(esr)?;
    if !(i_rms.is_finite() && i_rms >= 0.0) {
        return Err(Error::InvalidParameter(format!(
            "capacitor RMS current = {i_rms} A must be finite and ≥ 0"
        )));
    }
    super::finite("capacitor ESR loss (W)", esr * i_rms * i_rms)
}

fn check_esr(esr: f64) -> Result<()> {
    if esr.is_finite() && esr >= 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "ESR = {esr} Ω must be finite and ≥ 0"
        )))
    }
}

/// Checks the corner `points` of [`charge_swing`]; returns the period in s and the mean in A.
fn period_and_mean(points: &[(f64, f64)]) -> Result<(f64, f64)> {
    let bad = |m: &str| Err(Error::InvalidParameter(format!("ripple waveform: {m}")));
    if points.len() < 2 {
        return bad("needs at least two points");
    }
    if points
        .iter()
        .any(|(t, i)| !(t.is_finite() && i.is_finite()))
    {
        return bad("non-finite point");
    }
    if points.windows(2).any(|w| w[1].0 < w[0].0) {
        return bad("time must not decrease");
    }
    let period = points[points.len() - 1].0 - points[0].0;
    if period <= 0.0 {
        return bad("period must be > 0 s");
    }
    let area: f64 = points
        .windows(2)
        .map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0))
        .sum();
    Ok((period, area / period))
}

/// Peak-to-peak charge ΔQ in C (≥ 0) over one period of the current given by the corner
/// `points` (t in s, i in A): t non-decreasing from the first to the last point, which spans
/// one period (last t − first t > 0), linear between the points; two points at the same t
/// form a jump. A swing within the round-off of the mean (16·ε·max|i|·period) is returned as 0.
pub(crate) fn charge_swing(points: &[(f64, f64)]) -> Result<f64> {
    let (period, mean) = period_and_mean(points)?;
    let (mut q, mut q_min, mut q_max) = (0.0_f64, 0.0_f64, 0.0_f64);
    for w in points.windows(2) {
        let dt = w[1].0 - w[0].0;
        let (a, b) = (w[0].1 - mean, w[1].1 - mean);
        if a * b < 0.0 {
            // Zero crossing at the fraction s of the segment: Q(s) = Q + a·s·dt/2.
            let s = a / (a - b);
            let q_x = q + 0.5 * a * s * dt;
            q_min = q_min.min(q_x);
            q_max = q_max.max(q_x);
        }
        q += 0.5 * (a + b) * dt;
        q_min = q_min.min(q);
        q_max = q_max.max(q);
    }
    let dq = q_max - q_min;
    // A flat current leaves only the round-off of the mean (a few ulp of max|i|·period).
    let i_max = points.iter().fold(0.0_f64, |m, p| m.max(p.1.abs()));
    let round_off = 16.0 * f64::EPSILON * i_max * period;
    if dq.is_finite() {
        Ok(if dq <= round_off { 0.0 } else { dq })
    } else {
        Err(Error::NonFinite("ripple charge (C)".into()))
    }
}

/// Capacitance ΔQ/ΔV in F for the charge swing `dq` in C and the peak-to-peak voltage ripple
/// `delta_v` in V (finite, > 0).
pub(crate) fn capacitance_for_ripple(dq: f64, delta_v: f64) -> Result<f64> {
    super::check_positive("output voltage ripple ΔV (V)", delta_v)?;
    if dq <= 0.0 {
        return Err(Error::InvalidParameter(
            "the capacitor current has no AC part (no ripple): any capacitance meets ΔV".into(),
        ));
    }
    super::finite("output capacitance (F)", dq / delta_v)
}

/// Peak-to-peak voltage ripple ΔQ/C in V for the charge swing `dq` in C and the capacitance
/// `c` in F (finite, > 0).
pub(crate) fn ripple_for_capacitance(dq: f64, c: f64) -> Result<f64> {
    super::check_positive("output capacitance (F)", c)?;
    super::finite("output voltage ripple (V)", dq / c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangle_gives_the_textbook_charge() {
        // Symmetric triangle ΔI = 2 A over T = 1 s around 5 A: ΔQ = ΔI·T/8 = 0.25 C (Erickson &
        // Maksimović, ch. 2: the area of the triangle above the mean, ½·(T/2)·(ΔI/2)).
        let dq = charge_swing(&[(0.0, 4.0), (0.3, 6.0), (1.0, 4.0)]).unwrap();
        assert!((dq - 0.25).abs() < 1e-15, "{dq}");
    }

    #[test]
    fn pulsed_current_charges_the_off_time() {
        // Rectangular pulse of 10 A for 0.25 s, zero for 0.75 s: mean 2.5 A, the capacitor
        // supplies 2.5 A for 0.75 s: ΔQ = 1.875 C.
        let dq = charge_swing(&[(0.0, 10.0), (0.25, 10.0), (0.25, 0.0), (1.0, 0.0)]).unwrap();
        assert!((dq - 1.875).abs() < 1e-15, "{dq}");
    }

    #[test]
    fn flat_current_has_no_swing() {
        // Values whose mean area/period is not exact in binary.
        for i in [27.84, 0.1, 1e3 / 3.0, 54.11] {
            let t = 1.0 / 192.46e3;
            assert_eq!(
                charge_swing(&[(0.0, i), (0.3 * t, i), (t, i)]).unwrap(),
                0.0
            );
        }
    }

    #[test]
    fn invalid_waveforms_are_errors() {
        assert!(charge_swing(&[(0.0, 1.0)]).is_err());
        assert!(charge_swing(&[(0.0, 1.0), (0.0, 2.0)]).is_err());
        assert!(charge_swing(&[(0.0, 1.0), (1.0, f64::NAN)]).is_err());
        assert!(charge_swing(&[(0.0, 1.0), (1.0, 2.0), (0.5, 1.0)]).is_err());
        assert!(capacitance_for_ripple(0.0, 0.1).is_err());
        assert!(capacitance_for_ripple(1e-6, 0.0).is_err());
        assert!(ripple_for_capacitance(1e-6, -1.0).is_err());
    }
}
