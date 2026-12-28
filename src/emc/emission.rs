//! Disturbance voltage in dBµV and limit lines.

use serde::{Deserialize, Serialize};

use super::{harmonics, F_0_MIN, F_MAX, F_MIN};
use crate::circuit::ac::Complex;
use crate::{Error, Result};

/// Relative distance in frequency within which a spectral line lies on a corner of a limit.
const CORNER_TOL: f64 = 1e-6;

/// Lowest level in dBµV that is reported; an amplitude of 0 has no level.
pub const LEVEL_FLOOR: f64 = -40.0;

/// Level of the RMS voltage `v` (V, finite, ≥ 0) in dBµV: 20·lg(v / 1 µV), at least [`LEVEL_FLOOR`].
/// NaN stays NaN.
pub fn dbuv(v: f64) -> f64 {
    if v.is_nan() {
        v
    } else if v > 0.0 {
        (20.0 * (v / 1e-6).log10()).max(LEVEL_FLOOR)
    } else {
        LEVEL_FLOOR
    }
}

/// One of the four spectra of a [`Disturbance`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trace {
    /// Line 1 (positive line or phase). Limits apply to the lines.
    #[serde(rename = "line_1")]
    Line1,
    /// Line 2 (negative line or neutral).
    #[serde(rename = "line_2")]
    Line2,
    /// Common mode, (V_1 + V_2)/2.
    Common,
    /// Differential mode, (V_1 − V_2)/2.
    Differential,
}

/// Disturbance voltage of two lines at the measuring ports of their artificial networks: the
/// levels of the spectral lines from [`F_MIN`] on.
///
/// V_1 = V_common + V_differential and V_2 = V_common − V_differential, as phasors. Both parts
/// are voltages of one line, so that the larger one shows directly which part a filter must
/// reduce. (Some texts call V_1 − V_2 the differential-mode voltage, which is 6 dB more.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Disturbance {
    /// Fundamental frequency in Hz.
    pub f_0: f64,
    /// Frequencies of the lines in Hz, ascending, all multiples of `f_0`.
    pub f: Vec<f64>,
    /// Level of line 1 in dBµV (RMS).
    pub line_1: Vec<f64>,
    /// Level of line 2 in dBµV (RMS).
    pub line_2: Vec<f64>,
    /// Common-mode level in dBµV (RMS).
    pub common: Vec<f64>,
    /// Differential-mode level in dBµV (RMS).
    pub differential: Vec<f64>,
}

impl Disturbance {
    /// Spectrum of the voltages `v_1` and `v_2` (V) of the measuring ports against the reference
    /// at the times `t` (s) of one period (see [`harmonics`]), up to `f_max` in Hz
    /// ([`F_MIN`] … [`F_MAX`]).
    ///
    /// Errors: [`Error::Unsupported`] for a fundamental below [`F_0_MIN`];
    /// [`Error::InvalidParameter`] for `f_max` out of range or a period without a line up to it;
    /// those of [`harmonics`].
    pub fn from_voltages(t: &[f64], v_1: &[f64], v_2: &[f64], f_max: f64) -> Result<Self> {
        let period = match (t.first(), t.last()) {
            (Some(a), Some(b)) if b > a => b - a,
            _ => {
                return Err(Error::InvalidParameter(
                    "the disturbance voltage needs a period > 0 s".into(),
                ))
            }
        };
        let n = Self::lines(period, f_max)?.1;
        let phasors = |v: &[f64]| -> Result<Vec<Complex>> {
            let h = harmonics(t, v, n)?;
            let of = |(rms, phase): (&f64, &f64)| {
                let (s, c) = phase.sin_cos();
                Complex::new(c, s) * (std::f64::consts::SQRT_2 * rms)
            };
            Ok(h.rms.iter().zip(&h.phase).map(of).collect())
        };
        Self::from_phasors(period, f_max, &phasors(v_1)?, &phasors(v_2)?)
    }

    /// First and last harmonic (count) from [`F_MIN`] to `f_max` (Hz) for `period` in s.
    pub(super) fn lines(period: f64, f_max: f64) -> Result<(usize, usize)> {
        if !(F_MIN..=F_MAX).contains(&f_max) {
            return Err(Error::InvalidParameter(format!(
                "f_max must be {F_MIN} to {F_MAX} Hz, got {f_max}"
            )));
        }
        check_fundamental(1.0 / period)?;
        // Half a line of tolerance at both ends: 150 kHz is a multiple of many switching
        // frequencies and must not depend on rounding.
        let eps = 1e-6;
        let n = (f_max * period * (1.0 + eps)).floor() as usize;
        let first = (F_MIN * period * (1.0 - eps)).ceil().max(1.0) as usize;
        if n < first {
            return Err(Error::InvalidParameter(format!(
                "no harmonic of {} Hz lies between {F_MIN} and {f_max} Hz",
                1.0 / period
            )));
        }
        Ok((first, n))
    }

    /// [`Self::from_voltages`] for the phasors (peak, in V) of the harmonics 1, 2, … of both voltages.
    pub(super) fn from_phasors(
        period: f64,
        f_max: f64,
        v_1: &[Complex],
        v_2: &[Complex],
    ) -> Result<Self> {
        let (first, n) = Self::lines(period, f_max)?;
        let f_0 = 1.0 / period;
        let mut out = Self {
            f_0,
            f: Vec::with_capacity(n + 1 - first),
            line_1: Vec::new(),
            line_2: Vec::new(),
            common: Vec::new(),
            differential: Vec::new(),
        };
        for k in first..=n {
            let (a, b) = (v_1[k - 1], v_2[k - 1]);
            let level = |z: Complex| dbuv(z.abs() / std::f64::consts::SQRT_2);
            out.f.push(k as f64 * f_0);
            out.line_1.push(level(a));
            out.line_2.push(level(b));
            out.common.push(level((a + b) * 0.5));
            out.differential.push(level((a - b) * 0.5));
        }
        Ok(out)
    }

    /// Levels of `trace` in dBµV at [`Self::f`].
    pub fn levels(&self, trace: Trace) -> &[f64] {
        match trace {
            Trace::Line1 => &self.line_1,
            Trace::Line2 => &self.line_2,
            Trace::Common => &self.common,
            Trace::Differential => &self.differential,
        }
    }

    /// Margins of both lines to `limit`, at every frequency the limit covers the smaller one of
    /// the two, ascending by margin.
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid limit.
    pub fn margins(&self, limit: &LimitLine) -> Result<Vec<Margin>> {
        limit.validate()?;
        let mut out: Vec<Margin> = Vec::new();
        for (k, &f) in self.f.iter().enumerate() {
            let Some(at) = limit.level_at(f) else {
                continue;
            };
            let (trace, level) = if self.line_2[k] > self.line_1[k] {
                (Trace::Line2, self.line_2[k])
            } else {
                (Trace::Line1, self.line_1[k])
            };
            out.push(Margin {
                f,
                trace,
                level,
                limit: at,
                margin: at - level,
            });
        }
        out.sort_by(|a, b| a.margin.total_cmp(&b.margin));
        Ok(out)
    }
}

/// Refuses a fundamental frequency `f_0` in Hz below [`F_0_MIN`].
pub(super) fn check_fundamental(f_0: f64) -> Result<()> {
    // The period may be the difference of two times: allow for its rounding.
    if f_0 >= F_0_MIN * (1.0 - 1e-6) {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "the disturbance voltage of a circuit whose waveforms repeat with {f_0:.4} Hz: below \
         {F_0_MIN} Hz several spectral lines lie within the bandwidth of the measuring receiver, \
         and its reading does not follow from single lines (e.g. inverters with sine PWM, mains \
         rectifiers)"
    )))
}

/// Margin of one spectral line to a limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Margin {
    /// Frequency in Hz.
    pub f: f64,
    /// Line with the higher level.
    pub trace: Trace,
    /// Its level in dBµV.
    pub level: f64,
    /// Limit in dBµV.
    pub limit: f64,
    /// `limit` − `level` in dB; negative above the limit.
    pub margin: f64,
}

/// Corner of a [`LimitLine`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LimitPoint {
    /// Frequency in Hz (finite, > 0).
    pub f: f64,
    /// Limit in dBµV (finite).
    pub level: f64,
}

/// Limit over frequency: straight between its corners over the logarithm of the frequency, as in
/// the CISPR standards. Two corners at one frequency are a step; there the lower value applies
/// ("the lower limit applies at the band edges", 47 CFR 15.107).
/// Two corners with a gap in between that the limit does not cover are not possible; use two
/// limit lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LimitLine {
    /// At least 2 corners, frequencies non-decreasing.
    pub points: Vec<LimitPoint>,
}

impl LimitLine {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("limit line: {m}")));
        let (Some(first), Some(last)) = (self.points.first(), self.points.last()) else {
            return bad("needs at least 2 points".into());
        };
        if let Some(p) = self
            .points
            .iter()
            .find(|p| !(p.f.is_finite() && p.f > 0.0 && p.level.is_finite()))
        {
            return bad(format!(
                "needs finite levels and frequencies > 0 Hz, got {} dBµV at {} Hz",
                p.level, p.f
            ));
        }
        if self.points.windows(2).any(|w| w[1].f < w[0].f) || last.f <= first.f {
            return bad("the frequencies must ascend and span a range".into());
        }
        Ok(())
    }

    /// Limit in dBµV at `f` in Hz; `None` outside the line. The line must be valid
    /// ([`Self::validate`]).
    ///
    /// A frequency within 1e-6 of a corner counts as the corner: a harmonic is a multiple of
    /// 1/period and misses it by rounding.
    pub fn level_at(&self, f: f64) -> Option<f64> {
        self.points
            .windows(2)
            .filter(|w| w[0].f * (1.0 - CORNER_TOL) <= f && f <= w[1].f * (1.0 + CORNER_TOL))
            .map(|w| {
                if w[1].f == w[0].f {
                    w[0].level.min(w[1].level)
                } else {
                    let x = ((f / w[0].f).ln() / (w[1].f / w[0].f).ln()).clamp(0.0, 1.0);
                    w[0].level + x * (w[1].level - w[0].level)
                }
            })
            .reduce(f64::min)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn levels_in_dbuv() {
        assert_eq!(dbuv(1e-6), 0.0);
        assert!((dbuv(1.0) - 120.0).abs() < 1e-12);
        assert!((dbuv(1e-3) - 60.0).abs() < 1e-12);
        assert_eq!(dbuv(0.0), LEVEL_FLOOR);
    }

    /// Two sines with known common and differential parts: V_1 = 3 mV + 1 mV, V_2 = 3 mV − 1 mV
    /// in phase; in quadrature V_1 and V_2 have the same level, √10 mV.
    #[test]
    fn common_and_differential_mode_of_sines() {
        let period = 5e-6;
        let n = 20_000;
        let t: Vec<f64> = (0..=n).map(|k| period * k as f64 / n as f64).collect();
        let wave = |a: f64, phase: f64| {
            let f = 2.0 * PI * 5.0 / period;
            t.iter()
                .map(|x| 2f64.sqrt() * a * (f * x + phase).cos())
                .collect::<Vec<_>>()
        };
        let sum = |a: &[f64], b: &[f64], s: f64| -> Vec<f64> {
            a.iter().zip(b).map(|(x, y)| x + s * y).collect()
        };
        let cm = wave(3e-3, 0.0);
        let quadrature = 1e-5f64.sqrt();
        for (phase, v_1, v_2) in [(0.0, 4e-3, 2e-3), (PI / 2.0, quadrature, quadrature)] {
            let dm = wave(1e-3, phase);
            let d = Disturbance::from_voltages(&t, &sum(&cm, &dm, 1.0), &sum(&cm, &dm, -1.0), 30e6)
                .unwrap();
            let k = d.f.iter().position(|f| (f - 1e6).abs() < 1.0).unwrap();
            for (trace, v) in [
                (Trace::Common, 3e-3),
                (Trace::Differential, 1e-3),
                (Trace::Line1, v_1),
                (Trace::Line2, v_2),
            ] {
                assert!((d.levels(trace)[k] - dbuv(v)).abs() < 1e-3, "{trace:?}");
            }
        }
    }

    #[test]
    fn frequency_range_of_the_lines() {
        let lines = |f_0: f64, f_max: f64| {
            let t = [0.0, 0.5 / f_0, 0.5 / f_0, 1.0 / f_0];
            let v = [1.0, 1.0, -1.0, -1.0];
            Disturbance::from_voltages(&t, &v, &v, f_max)
        };
        let d = lines(50e3, 30e6).unwrap();
        assert_eq!(d.f.len(), 598);
        assert!((d.f[0] - 150e3).abs() < 1.0 && (d.f[597] - 30e6).abs() < 10.0);
        // The first harmonic above 150 kHz.
        assert!((lines(100e3, 1e6).unwrap().f[0] - 200e3).abs() < 1.0);
        assert!(lines(9e3, 1e6).is_ok());
        assert!(matches!(lines(8e3, 1e6), Err(Error::Unsupported(_))));
        assert!(lines(1e6, 0.5e6).is_err());
        assert!(lines(50e3, 31e6).is_err());
    }

    /// Falling part of the class B quasi-peak limit of CISPR 11: 66 dBµV at 150 kHz, 56 dBµV at
    /// 500 kHz, linear in lg f. Halfway in lg f, at √(150·500) kHz, it is 61 dBµV. At a step the
    /// lower limit applies.
    #[test]
    fn limit_line_in_the_logarithm_of_the_frequency() {
        let p = |f, level| LimitPoint { f, level };
        let l = LimitLine {
            points: vec![
                p(150e3, 66.0),
                p(500e3, 56.0),
                p(5e6, 56.0),
                p(5e6, 60.0),
                p(30e6, 60.0),
            ],
        };
        l.validate().unwrap();
        assert!((l.level_at((150e3f64 * 500e3).sqrt()).unwrap() - 61.0).abs() < 1e-9);
        assert_eq!(l.level_at(150e3), Some(66.0));
        assert_eq!(l.level_at(5e6), Some(56.0));
        assert_eq!(l.level_at(5.01e6), Some(60.0));
        assert_eq!(l.level_at(30e6), Some(60.0));
        assert_eq!(l.level_at(149e3), None);
        // Within rounding of a corner: the lower limit on both sides, and no gap at the ends.
        for r in [1.0 - 1e-15, 1.0 + 1e-15] {
            assert!((l.level_at(5e6 * r).unwrap() - 56.0).abs() < 1e-9);
            assert!((l.level_at(150e3 * r).unwrap() - 66.0).abs() < 1e-9);
            assert!((l.level_at(30e6 * r).unwrap() - 60.0).abs() < 1e-9);
        }
        assert_eq!(l.level_at(31e6), None);
        for points in [
            vec![],
            vec![p(1e6, 50.0)],
            vec![p(1e6, 50.0), p(1e6, 60.0)],
            vec![p(2e6, 50.0), p(1e6, 60.0)],
            vec![p(0.0, 50.0), p(1e6, 60.0)],
            vec![p(1e5, f64::NAN), p(1e6, 60.0)],
        ] {
            assert!(LimitLine { points }.validate().is_err());
        }
    }

    #[test]
    fn margins_are_sorted_and_take_the_higher_line() {
        let d = Disturbance {
            f_0: 100e3,
            f: vec![200e3, 300e3, 400e3, 40e6],
            line_1: vec![50.0, 70.0, 40.0, 90.0],
            line_2: vec![55.0, 60.0, 30.0, 90.0],
            common: vec![0.0; 4],
            differential: vec![0.0; 4],
        };
        let l = LimitLine {
            points: vec![
                LimitPoint {
                    f: 150e3,
                    level: 60.0,
                },
                LimitPoint {
                    f: 30e6,
                    level: 60.0,
                },
            ],
        };
        let m = d.margins(&l).unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(
            (m[0].f, m[0].margin, m[0].trace),
            (300e3, -10.0, Trace::Line1)
        );
        assert_eq!(
            (m[1].f, m[1].margin, m[1].trace),
            (200e3, 5.0, Trace::Line2)
        );
        assert_eq!(m[2].margin, 20.0);
    }

    /// 1/period is not exactly the switching frequency, so the harmonics miss the corners of a
    /// limit by rounding. CISPR 11 class A: 79 dBµV up to 500 kHz, 73 dBµV above; at 500 kHz the
    /// lower value applies, and 150 kHz belongs to the range.
    #[test]
    fn harmonics_on_the_corners_of_a_limit() {
        let point = |f, level| LimitPoint { f, level };
        let limit = LimitLine {
            points: vec![
                point(150e3, 79.0),
                point(500e3, 79.0),
                point(500e3, 73.0),
                point(30e6, 73.0),
            ],
        };
        for period in [1e-5, 2e-5, 4e-6 / 3.0 * 5.0] {
            let n = 4000;
            let t: Vec<f64> = (0..=n).map(|k| period * k as f64 / n as f64).collect();
            let v: Vec<f64> = t.iter().map(|x| (x / period - 0.5).abs()).collect();
            let d = Disturbance::from_voltages(&t, &v, &v, 30e6).unwrap();
            let m = d.margins(&limit).unwrap();
            assert_eq!(m.len(), d.f.len(), "{period}");
            for m in m {
                let want = if m.f < 499e3 { 79.0 } else { 73.0 };
                assert_eq!(m.limit, want, "{} Hz", m.f);
            }
        }
    }
}
