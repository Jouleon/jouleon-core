//! Start values of an EMC filter from the attenuation that is missing.
//!
//! **Attenuation.** The disturbance without a filter is split into its common-mode and
//! differential-mode part. Both add up in one line, in the worst case with the same phase, so that
//! each has to stay 20·lg 2 = 6 dB below the limit, less a reserve ([`required_attenuation`]).
//!
//! **Corner frequency.** An LC filter of n stages attenuates by 40·n dB per decade above its corner
//! frequency. The line of this slope that touches the needed attenuation from above gives it
//! ([`corner_frequency`]; F.-Y. Shih, D. Y. Chen, Y.-P. Wu, Y.-T. Chen, "A procedure for designing
//! EMI filters for AC line applications", IEEE Trans. Power Electronics 11(1), 1996).
//!
//! **Parts**, each stage with f_c = 1/(2π√(LC)):
//!
//! ```text
//! common mode:        L_cm·2·C_y = 1/(2π f_c,cm)²     C_y: one capacitor from each line to earth
//! differential mode:  L_dm·C_x   = 1/(2π f_c,dm)²     L_dm along both lines
//! ```
//!
//! C_y is limited by the leakage current at the mains frequency ([`y_capacitance_limit`]). The
//! choke brings its stray inductance to the differential mode; what is missing are inductors of
//! their own.
//!
//! The order of the parts matters: seen from the converter the common mode has a source of high
//! impedance and needs C_y before the choke; the differential mode comes from the DC link
//! capacitor, a source of low impedance, and needs the inductance before C_x.
//!
//! These are start values. They know nothing of the parasitics, the saturation of the choke and the
//! change of the filter by the converter; only the calculation with the filter in the circuit
//! shows the result.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{Disturbance, LimitLine, Trace};
use crate::passives::{check_non_negative, check_positive, finite};
use crate::{Error, Result};

/// Needed attenuation at one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttenuationPoint {
    /// Frequency in Hz.
    pub f: f64,
    /// Attenuation in dB.
    pub a: f64,
}

/// Attenuation that the mode `trace` of `d` needs to stay `reserve` dB (finite, ≥ 0) below `limit`
/// in each line: level − (limit − reserve − 6.02 dB), at every spectral line at which it is
/// positive and the limit exists.
///
/// Errors: [`Error::InvalidParameter`] for an invalid limit or reserve, or for a trace that is
/// not a mode.
pub fn required_attenuation(
    d: &Disturbance,
    trace: Trace,
    limit: &LimitLine,
    reserve: f64,
) -> Result<Vec<AttenuationPoint>> {
    if !matches!(trace, Trace::Common | Trace::Differential) {
        return Err(Error::InvalidParameter(
            "the needed attenuation is defined for the common and the differential mode".into(),
        ));
    }
    check_non_negative("reserve to the limit (dB)", reserve)?;
    let both = 20.0 * 2f64.log10();
    limit.validate()?;
    Ok(d.f
        .iter()
        .zip(d.levels(trace))
        .filter_map(|(&f, level)| {
            let a = level - (limit.level_at(f)? - reserve - both);
            (a > 0.0).then_some(AttenuationPoint { f, a })
        })
        .collect())
}

/// Highest corner frequency in Hz of a filter of `stages` LC stages (1 or 2) that reaches the
/// attenuation of all `points` on its asymptote of 40 dB per decade and stage:
/// f_c = min f·10^(−A/(40·n)). `None` without a point.
///
/// Errors: [`Error::InvalidParameter`] for another number of stages or invalid points.
pub fn corner_frequency(points: &[AttenuationPoint], stages: u32) -> Result<Option<f64>> {
    check_stages(stages)?;
    let mut f_c: Option<f64> = None;
    for p in points {
        check_positive("attenuation point f (Hz)", p.f)?;
        check_non_negative("attenuation point a (dB)", p.a)?;
        let f = p.f * 10f64.powf(-p.a / (40.0 * f64::from(stages)));
        f_c = Some(f_c.map_or(f, |x| x.min(f)));
    }
    Ok(f_c)
}

fn check_stages(stages: u32) -> Result<()> {
    if (1..=2).contains(&stages) {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "filter: 1 or 2 stages, got {stages}"
        )))
    }
}

/// Largest capacitance in F from one line to earth, of all stages together, for the leakage current
/// `i_leak` in A (RMS) at the mains voltage `v` in V (RMS, line to earth) of the frequency
/// `f_mains` in Hz: C = I/(2π·f·V). These are nominal values: a capacitor of +20 % at 110 % of the
/// voltage carries 1.32 times the current, so give a smaller `i_leak` for the worst case.
///
/// Errors: [`Error::InvalidParameter`] for values that are not finite and > 0.
pub fn y_capacitance_limit(i_leak: f64, v: f64, f_mains: f64) -> Result<f64> {
    check_positive("leakage current (A)", i_leak)?;
    check_positive("mains voltage (V)", v)?;
    check_positive("mains frequency (Hz)", f_mains)?;
    finite("Y capacitance (F)", i_leak / (2.0 * PI * f_mains * v))
}

/// Input of [`design_filter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterTargets {
    /// Needed attenuation of the common mode; empty: none.
    pub common_mode: Vec<AttenuationPoint>,
    /// Needed attenuation of the differential mode; empty: none.
    pub differential_mode: Vec<AttenuationPoint>,
    /// LC stages in series, 1 or 2 (count).
    pub stages: u32,
    /// Largest capacitance from one line to earth in F (finite, > 0), all stages together, e.g.
    /// from [`y_capacitance_limit`].
    pub c_y_max: f64,
    /// Capacitance of the X capacitor of each stage in F (finite, > 0).
    pub c_x: f64,
    /// Stray inductance of the choke (both windings in series opposition) as a part of its
    /// common-mode inductance (dimensionless, 0 < k < 1), typically 0.5 % to 2 %.
    pub leakage_ratio: f64,
}

/// Values of each stage of a filter, see [`design_filter`]. All stages are equal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilterValues {
    /// Number of stages (count).
    pub stages: u32,
    /// Corner frequency of the common mode in Hz; `None`: no attenuation needed.
    pub f_c_cm: Option<f64>,
    /// Corner frequency of the differential mode in Hz; `None`: no attenuation needed.
    pub f_c_dm: Option<f64>,
    /// Inductance L_cm of the choke in H (one winding, other open); 0: no choke.
    pub l_cm: f64,
    /// Stray inductance of the choke in H (both windings in series opposition).
    pub l_dm_choke: f64,
    /// Capacitance from each line to earth in F; 0: none.
    pub c_y: f64,
    /// Further inductance in each line in H; 0: none.
    pub l_dm_line: f64,
    /// Capacitance between the lines in F; 0: none.
    pub c_x: f64,
}

/// Start values of a filter (module `design`).
///
/// 1. C_y = the largest value of the E6 series up to `c_y_max`/n.
/// 2. L_cm = 1/((2πf_c,cm)²·2·C_y), rounded up to the E6 series.
/// 3. L_dm = 1/((2πf_c,dm)²·C_x) along both lines. What the choke does not bring is split
///    between the lines and rounded up to the E6 series.
///
/// Errors: [`Error::InvalidParameter`] for invalid values.
pub fn design_filter(t: &FilterTargets) -> Result<FilterValues> {
    check_positive("c_y_max (F)", t.c_y_max)?;
    check_positive("c_x (F)", t.c_x)?;
    if !(t.leakage_ratio > 0.0 && t.leakage_ratio < 1.0) {
        return Err(Error::InvalidParameter(format!(
            "leakage_ratio must be between 0 and 1, got {}",
            t.leakage_ratio
        )));
    }
    let f_c_cm = corner_frequency(&t.common_mode, t.stages)?;
    let f_c_dm = corner_frequency(&t.differential_mode, t.stages)?;
    let inductance = |f_c: f64, c: f64| {
        finite(
            "filter inductance (H)",
            1.0 / ((2.0 * PI * f_c).powi(2) * c),
        )
    };
    let (mut l_cm, mut c_y, mut l_dm_choke) = (0.0, 0.0, 0.0);
    if let Some(f_c) = f_c_cm {
        c_y = e6(t.c_y_max / f64::from(t.stages), false);
        l_cm = e6(inductance(f_c, 2.0 * c_y)?, true);
        l_dm_choke = t.leakage_ratio * l_cm;
    }
    let (mut c_x, mut l_dm_line) = (0.0, 0.0);
    if let Some(f_c) = f_c_dm {
        c_x = t.c_x;
        let missing = inductance(f_c, c_x)? - l_dm_choke;
        if missing > 0.0 {
            l_dm_line = e6(missing / 2.0, true);
        }
    }
    Ok(FilterValues {
        stages: t.stages,
        f_c_cm,
        f_c_dm,
        l_cm,
        l_dm_choke,
        c_y,
        l_dm_line,
        c_x,
    })
}

/// Next value of the E6 series (IEC 60063) at or above (`up`) or at or below `x` (finite, > 0).
fn e6(x: f64, up: bool) -> f64 {
    const SERIES: [f64; 7] = [1.0, 1.5, 2.2, 3.3, 4.7, 6.8, 10.0];
    let mut decade = x.log10().floor() as i32;
    let mut m = x / 10f64.powi(decade);
    // Rounding of the logarithm at a power of ten.
    if m < 1.0 {
        (m, decade) = (m * 10.0, decade - 1);
    } else if m >= 10.0 {
        (m, decade) = (m / 10.0, decade + 1);
    }
    let near = 1e-9;
    let s = if up {
        SERIES.iter().find(|s| **s >= m * (1.0 - near))
    } else {
        SERIES.iter().rev().find(|s| **s <= m * (1.0 + near))
    };
    // Through the decimal text, so that 4.7e-9 is the number 4.7e-9.
    let s = s.copied().unwrap_or(1.0);
    format!("{s}e{decade}").parse().unwrap_or(x)
}

/// Series circuit of R and C across the capacitor of an LC filter, see [`damping_branch`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DampingBranch {
    /// Resistance R_d in Ω.
    pub r_d: f64,
    /// Capacitance C_d in F.
    pub c_d: f64,
    /// Largest output impedance of the filter with the branch in Ω.
    pub z_max: f64,
}

/// Damping branch R_d–C_d in parallel with the capacitor `c` in F of an LC filter with the
/// inductance `l` in H, for C_d = `n`·C (n finite, > 0), with the resistance that gives the lowest
/// maximum of the output impedance:
///
/// ```text
/// R_d = √(L/C)·√((2 + n)·(4 + 3n)/(2n²·(4 + n))),     |Z|_max = √(L/C)·√(2·(2 + n))/n
/// ```
///
/// (R. W. Erickson, "Optimal single resistor damping of input filters", IEEE APEC 1999;
/// Erickson & Maksimović, *Fundamentals of Power Electronics*, 2nd ed., section 10.4.) It holds for
/// a supply without impedance and parts without losses.
///
/// Errors: [`Error::InvalidParameter`] for invalid values.
pub fn damping_branch(l: f64, c: f64, n: f64) -> Result<DampingBranch> {
    check_positive("filter l (H)", l)?;
    check_positive("filter c (F)", c)?;
    check_positive("damping ratio n", n)?;
    let r_0 = (l / c).sqrt();
    let r_d = r_0 * ((2.0 + n) * (4.0 + 3.0 * n) / (2.0 * n * n * (4.0 + n))).sqrt();
    Ok(DampingBranch {
        r_d: finite("damping resistance (Ω)", r_d)?,
        c_d: finite("damping capacitance (F)", n * c)?,
        z_max: finite("output impedance (Ω)", r_0 * (2.0 * (2.0 + n)).sqrt() / n)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emc::LimitPoint;

    /// 60 dB at 200 kHz and 66 dB at 600 kHz: one stage 200 kHz/10^1.5 = 6.325 kHz (the second
    /// point gives 13.4 kHz), two stages 200 kHz/10^0.75 = 35.57 kHz.
    #[test]
    fn corner_frequency_by_hand() {
        let p = |f, a| AttenuationPoint { f, a };
        let points = [p(200e3, 60.0), p(600e3, 66.0)];
        let f = |n| corner_frequency(&points, n).unwrap().unwrap();
        assert!((f(1) - 6324.6).abs() < 0.1);
        assert!((f(2) - 35565.6).abs() < 0.1);
        assert_eq!(corner_frequency(&[], 1).unwrap(), None);
        assert!(corner_frequency(&points, 3).is_err());
        assert!(corner_frequency(&[p(1.0, -1.0)], 1).is_err());
    }

    /// 3.5 mA at 230 V, 50 Hz: 3.5e-3/(2π·50·230) = 48.4 nF.
    #[test]
    fn y_capacitance_by_hand() {
        let c = y_capacitance_limit(3.5e-3, 230.0, 50.0).unwrap();
        assert!((c - 48.44e-9).abs() < 0.01e-9, "{c}");
        assert!(y_capacitance_limit(0.0, 230.0, 50.0).is_err());
    }

    /// Common mode 60 dB at 200 kHz (f_c = 6.325 kHz) with 10 nF per line at most:
    /// L = 1/((2π·6325)²·20 nF) = 31.66 mH, E6: 33 mH. Differential mode 40 dB at 200 kHz
    /// (f_c = 20 kHz), 0.47 µF: L_dm = 1/((2π·20 kHz)²·0.47 µF) = 134.7 µH; the choke brings
    /// 1 % · 33 mH = 330 µH, enough. With 0.1 % (33 µH) 101.7 µH are missing, 50.9 µH per line,
    /// E6: 68 µH.
    #[test]
    fn values_by_hand() {
        let p = |a| vec![AttenuationPoint { f: 200e3, a }];
        let mut t = FilterTargets {
            common_mode: p(60.0),
            differential_mode: p(40.0),
            stages: 1,
            c_y_max: 12e-9,
            c_x: 0.47e-6,
            leakage_ratio: 0.01,
        };
        let v = design_filter(&t).unwrap();
        assert_eq!((v.c_y, v.l_cm, v.c_x), (10e-9, 33e-3, 0.47e-6));
        assert!((v.l_dm_choke - 330e-6).abs() < 1e-12);
        assert_eq!(v.l_dm_line, 0.0);
        t.leakage_ratio = 0.001;
        assert_eq!(design_filter(&t).unwrap().l_dm_line, 68e-6);
        // Two stages: f_c = 35.57 kHz, C_y = 6 nF → 4.7 nF, L = 1/((2π·35566)²·9.4 nF)
        // = 2.130 mH → 2.2 mH.
        t.stages = 2;
        let v = design_filter(&t).unwrap();
        assert_eq!((v.c_y, v.l_cm), (4.7e-9, 2.2e-3));
        // Nothing to do: no parts.
        t.common_mode.clear();
        t.differential_mode.clear();
        let v = design_filter(&t).unwrap();
        assert_eq!((v.l_cm, v.c_y, v.l_dm_line, v.c_x), (0.0, 0.0, 0.0, 0.0));
        t.leakage_ratio = 0.0;
        assert!(design_filter(&t).is_err());
    }

    #[test]
    fn e6_series() {
        for (x, up, down) in [
            (4.7e-9, 4.7e-9, 4.7e-9),
            (4.8e-9, 6.8e-9, 4.7e-9),
            (1e-6, 1e-6, 1e-6),
            (9.0, 10.0, 6.8),
            (0.0999999999999, 0.1, 0.1),
        ] {
            assert_eq!((e6(x, true), e6(x, false)), (up, down), "{x}");
        }
    }

    /// n = 1: √((3·7)/(2·5)) = 1.4491, √6 = 2.4495.
    #[test]
    fn damping_by_hand() {
        let d = damping_branch(4e-6, 1e-6, 1.0).unwrap();
        assert!((d.r_d - 2.0 * 1.449_138).abs() < 1e-5);
        assert!((d.z_max - 2.0 * 2.449_490).abs() < 1e-5);
        assert_eq!(d.c_d, 1e-6);
        assert!(damping_branch(4e-6, 1e-6, 0.0).is_err());
    }

    /// Two equal square waves in both lines: only common mode. Its level is that of the line, so
    /// the needed attenuation is level − limit + reserve + 6.02 dB.
    #[test]
    fn needed_attenuation_of_a_mode() {
        let (t, v) = ([0.0, 2.5e-6, 2.5e-6, 5e-6], [0.01, 0.01, -0.01, -0.01]);
        let d = Disturbance::from_voltages(&t, &v, &v, 1e6).unwrap();
        let point = |f, level| LimitPoint { f, level };
        let limit = LimitLine {
            points: vec![point(150e3, 60.0), point(30e6, 60.0)],
        };
        let a = required_attenuation(&d, Trace::Common, &limit, 5.0).unwrap();
        // 200 kHz: 4/π·10 mV/√2 = 9.003 mV = 79.09 dBµV.
        assert!((a[0].f - 200e3).abs() < 1e-3);
        assert!((a[0].a - (79.088 - 60.0 + 5.0 + 6.0206)).abs() < 0.01);
        let none = required_attenuation(&d, Trace::Differential, &limit, 5.0).unwrap();
        assert!(none.is_empty());
        assert!(required_attenuation(&d, Trace::Line1, &limit, 5.0).is_err());
        assert!(required_attenuation(&d, Trace::Common, &limit, -1.0).is_err());
    }
}
