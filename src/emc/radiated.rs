//! Estimate of the radiated emission of cables and current loops, 30 MHz to 300 MHz.
//!
//! - [`element_field`], [`loop_field`]: complete field of a short current element and of a small
//!   loop, valid at every distance.
//! - [`Cable`], [`Loop`]: the two sources, [`AntennaSetup`]: where the antenna stands.
//! - [`cable_transfer`], [`loop_transfer`]: field strength per ampere over the frequency, as a
//!   band ([`Transfer`]).
//! - [`Transfer::field`]: field strength for a given current; [`Transfer::allowed_current`]: the
//!   current at which the field reaches a limit.
//!
//! **Near field.** At 1 m neither the distance is large against λ/2π (1.6 m at 30 MHz) nor against
//! the length of a cable, and the far-field formulas are several dB off. The cable therefore is a chain
//! of short elements, and every element has its complete field with the terms 1/r, 1/r² and 1/r³. The
//! same calculation holds at 1 m, 3 m and 10 m. A result must not be converted from one distance to
//! another.
//!
//! **Current.** Every current is the *total* common-mode current of the cable, i.e. what a current
//! probe around all of its conductors reads, and for a cable that is not short the largest one along
//! it. (Some texts take the current of one conductor of a pair, which is 6 dB less.) Current and field
//! strength are RMS values.
//!
//! **The bench at 1 m.** An endless plane 50 mm below a cable cancels most of its field, and without a
//! plane nothing is cancelled: the two cases mostly lie 5 to 25 dB apart, and near a minimum of the field
//! much more, where the case with plane can also be the higher one. The plane of a real bench ends 100 mm
//! in front of the cable. A calculation of such a plane as a wire grid (NEC-2, `tests/nec2/radiated_cable.py`) gives values
//! mostly within 10 dB of the case with plane, so the highest case is a cautious one, above all below
//! 100 MHz.
//!
//! **Unknown far end.** The field of every lossless termination lies between those of the three far ends
//! together: a physics review found an excess of at most 0.02 dB at 1 m, 3 m and 10 m.
//!
//! **Zeros.** A cable with a known far end has frequencies at which its ideal current cancels at the point of the
//! antenna. A real antenna of finite size does not see them, so narrow minima of the field and narrow maxima of the
//! allowed current must not be used.
//!
//! **What the result is.** Real cables are not straight, their far end is rarely known, and the
//! ground plane of a test bench is neither endless nor absent. The estimate calculates the cases that
//! are left open and gives the lowest and the highest of them. It is no bound: enclosures, shields, heat sinks,
//! other cables, the size of the antenna and the reflections of a real chamber are missing. The result is an aid for the
//! design and no proof that a limit is met.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::{dbuv, LimitLine};
use crate::circuit::ac::Complex;
use crate::{Error, Result};

/// Speed of light in vacuum in m/s (exact, SI).
pub const C_0: f64 = 299_792_458.0;

/// Wave impedance of free space in Ω, μ₀·c (CODATA 2018).
pub const ETA_0: f64 = 376.730_313_668;

/// Lowest frequency of the estimate in Hz. Below it the antenna of a 1 m setup is a rod that sees
/// the voltage of the cable instead of its current, and limits are given for conducted emission.
pub const F_MIN: f64 = 30e6;

/// Highest frequency of the estimate in Hz. Above it the bends and the ends of a cable decide.
pub const F_MAX: f64 = 300e6;

/// Longest cable in m.
pub const MAX_LENGTH: f64 = 10.0;

/// Shortest cable in m.
pub const MIN_LENGTH: f64 = 0.01;

/// Smallest height of a source above the plane or the floor in m.
pub const MIN_HEIGHT: f64 = 1e-3;

/// Height of the antenna above the plane of the bench in m ([`Site::Bench`]).
pub const BENCH_ANTENNA_HEIGHT: f64 = 0.1;

/// Lowest and highest antenna position of a test site in m (CISPR 16-2-3).
pub const ANTENNA_HEIGHTS: [f64; 2] = [1.0, 4.0];

/// Default height of cable and loop above the plane of the bench in m (CISPR 25).
pub const BENCH_HEIGHT: f64 = 0.05;

/// Default height of cable and loop on a test site in m: the table of table-top equipment.
pub const TABLE_HEIGHT: f64 = 0.8;

/// Smallest and largest antenna distance in m.
const DISTANCES: [f64; 2] = [0.5, 30.0];

/// Largest height of a source in m.
pub(super) const MAX_HEIGHT: f64 = 4.0;

/// Elements per wavelength (count).
const PER_WAVELENGTH: f64 = 24.0;

/// Elements per antenna distance (count).
const PER_DISTANCE: f64 = 12.0;

/// Largest step of the azimuth in rad (15°).
const AZIMUTH_STEP: f64 = PI / 12.0;

/// Largest diameter of a loop as a part of the wavelength (dimensionless). The current of a loop of this size
/// is no longer the same everywhere, but its largest far field still changes by less than 0.1 dB.
const LOOP_PER_WAVELENGTH: f64 = 0.1;

/// Largest diameter of a loop as a part of the antenna distance (dimensionless).
const LOOP_PER_DISTANCE: f64 = 0.2;

/// Point or vector: x along the cable, y towards the antenna, z up, in m.
pub type Vec3 = [f64; 3];

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// e^(−jx).
fn turn(x: f64) -> Complex {
    let (sin, cos) = x.sin_cos();
    Complex::new(cos, -sin)
}

/// Factors a (Ω/m²) and b (Ω/m⁴) of the field of a short element, E = I·[dl·a − r·(r·dl)·b]; see
/// [`element_field`].
fn element_terms(k: f64, r: Vec3) -> [Complex; 2] {
    let d2 = dot(r, r);
    let d = d2.sqrt();
    let x = k * d;
    let g = turn(x) * Complex::new(0.0, -k * ETA_0 / (4.0 * PI * d));
    let xx = 1.0 / (x * x);
    [
        g * Complex::new(1.0 - xx, -1.0 / x),
        g * Complex::new(1.0 - 3.0 * xx, -3.0 / x) * (1.0 / d2),
    ]
}

/// Electric field in V/m of a short element (Hertzian dipole) in free space that carries 1 A.
///
/// ```text
/// E = −jkη₀/(4πd)·e^(−jkd)·[dl·(1 + 1/(jkd) − 1/(kd)²) − u·(u·dl)·(1 + 3/(jkd) − 3/(kd)²)]
/// ```
///
/// with u = `r`/d and k = 2πf/c (C. A. Balanis, *Antenna Theory*, 4th ed., section 4.2; J. D. Jackson,
/// *Classical Electrodynamics*, 3rd ed., eq. 9.18). `f` in Hz (> 0), `dl` in m: length and direction of the
/// element, short against λ and against d; `r` in m (not 0): from the element to the point.
pub fn element_field(f: f64, dl: Vec3, r: Vec3) -> [Complex; 3] {
    let [a, b] = element_terms(2.0 * PI * f / C_0, r);
    let along = dot(r, dl);
    [0, 1, 2].map(|c| a * dl[c] - b * (along * r[c]))
}

/// Electric field in V/m of a small loop in free space that carries 1 A.
///
/// ```text
/// E = −η₀·k²/(4πd)·e^(−jkd)·(1 + 1/(jkd))·(u × m)
/// ```
///
/// (Balanis, section 5.2; Jackson, eq. 9.36.) `f` in Hz (> 0), `m` in m²: area with the direction of its
/// normal; `r` in m (not 0): from the loop to the point. The loop is small against λ and against d.
pub fn loop_field(f: f64, m: Vec3, r: Vec3) -> [Complex; 3] {
    let k = 2.0 * PI * f / C_0;
    let d = dot(r, r).sqrt();
    let x = k * d;
    let g = turn(x) * Complex::new(1.0, -1.0 / x) * (-ETA_0 * k * k / (4.0 * PI * d * d));
    cross(r, m).map(|c| g * c)
}

/// Where the antenna stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Site {
    /// Bench with a ground plane, as for components of vehicles (CISPR 25, UN Regulation No. 10): cable
    /// parallel to the antenna, antenna at a fixed height of [`BENCH_ANTENNA_HEIGHT`]. The plane ends
    /// close to the cable, so it is calculated both as endless and as absent.
    Bench,
    /// Test site with a reflecting floor (CISPR 16-2-3): the equipment turns, and the antenna
    /// moves over [`ANTENNA_HEIGHTS`]; the highest value counts.
    TestSite,
}

/// Distance and kind of the measurement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AntennaSetup {
    /// Horizontal distance in m from the cable or the loop to the antenna (0.5 to 30). While a cable turns
    /// on a [`Site::TestSite`], from its nearest end.
    pub distance: f64,
    /// Kind of the site.
    pub site: Site,
}

impl AntennaSetup {
    /// 1 m on a bench.
    pub const BENCH_1_M: Self = Self {
        distance: 1.0,
        site: Site::Bench,
    };
    /// 3 m on a test site.
    pub const SITE_3_M: Self = Self {
        distance: 3.0,
        site: Site::TestSite,
    };
    /// 10 m on a test site.
    pub const SITE_10_M: Self = Self {
        distance: 10.0,
        site: Site::TestSite,
    };

    /// Checks the range of the distance ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        in_range(
            "antenna distance",
            self.distance,
            DISTANCES[0],
            DISTANCES[1],
        )
    }

    /// Default height in m of a source above the plane or the floor.
    pub fn default_height(&self) -> f64 {
        match self.site {
            Site::Bench => BENCH_HEIGHT,
            Site::TestSite => TABLE_HEIGHT,
        }
    }

    /// Antenna heights in m to look at for the wavelength `lambda` in m.
    fn antenna_heights(&self, lambda: f64) -> Vec<f64> {
        match self.site {
            Site::Bench => vec![BENCH_ANTENNA_HEIGHT],
            Site::TestSite => {
                let [a, b] = ANTENNA_HEIGHTS;
                let n = ((b - a) / (lambda / 8.0)).ceil().max(6.0) as usize;
                (0..=n).map(|k| a + (b - a) * k as f64 / n as f64).collect()
            }
        }
    }

    /// Which grounds to calculate: with an ideal, endless plane at z = 0 or without.
    fn grounds(&self) -> &'static [bool] {
        match self.site {
            Site::Bench => &[true, false],
            Site::TestSite => &[true],
        }
    }
}

/// How the cable runs on a [`Site::TestSite`]. On a bench it always is horizontal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    /// Straight at a constant height. A far end that is not open goes down to the floor.
    Horizontal,
    /// Straight down from its height; what is longer lies on the floor, where the floor cancels its
    /// field.
    Down,
}

/// What the far end of a cable is connected to, for the common mode. It sets the distribution of
/// the current along the cable, which follows a line without losses (C. R. Paul, *Introduction to
/// Electromagnetic Compatibility*, 2nd ed., section 8.1.3). d is the distance from the far end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FarEnd {
    /// Low impedance to the reference (earthed equipment, artificial network): I ∝ cos(kd). The
    /// current of a short cable is the same everywhere.
    Low,
    /// Open (floating equipment): I ∝ sin(kd), at a short cable a triangle.
    Open,
    /// Matched: a wave that runs away from the converter, |I| constant.
    Matched,
}

const FAR_ENDS: [FarEnd; 3] = [FarEnd::Low, FarEnd::Open, FarEnd::Matched];

/// A cable with common-mode current.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Cable {
    /// Length in m ([`MIN_LENGTH`] to [`MAX_LENGTH`]). A horizontal cable whose far end is not open goes down to
    /// the plane or the floor there; this piece is not part of the length.
    pub length: f64,
    /// Height above the plane or the floor in m ([`MIN_HEIGHT`] to 4); `None`:
    /// [`AntennaSetup::default_height`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    /// Route on a test site; `None`: not known, all are calculated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Route>,
    /// Far end; `None`: not known, all are calculated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub far_end: Option<FarEnd>,
}

impl Cable {
    /// Cable of `length` in m of which nothing else is known.
    pub const fn new(length: f64) -> Self {
        Self {
            length,
            height: None,
            route: None,
            far_end: None,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        in_range("cable length", self.length, MIN_LENGTH, MAX_LENGTH)?;
        check_height("cable", self.height)
    }

    /// Way of the common-mode current in m from the converter to the plane or the floor at the far end:
    /// `length` and the vertical pieces that [`cable_transfer`] adds. A route or a far end that is not known
    /// counts as horizontal and as closed.
    pub fn way(&self, setup: &AntennaSetup) -> f64 {
        let h = self.height.unwrap_or(setup.default_height());
        if setup.site == Site::TestSite && self.route == Some(Route::Down) {
            return self.length;
        }
        let closed = self.far_end != Some(FarEnd::Open);
        path_length(&horizontal_path(self.length, h, setup.site, closed))
    }
}

/// Corners of a horizontal cable of the length `l` in the height `h` (m) over a plane, from the converter to
/// the far end, which goes down to the plane if it is `closed`.
fn horizontal_path(l: f64, h: f64, site: Site, closed: bool) -> Vec<Vec3> {
    let [a, b] = [-0.5, 0.5].map(|s| [s * l, 0.0, h]);
    let mut out = vec![[a[0], 0.0, 0.0], a, b, [b[0], 0.0, 0.0]];
    if !closed {
        out.pop();
    }
    // The converter stands on the plane of a bench, but on the table of a test site.
    if site == Site::TestSite {
        out.remove(0);
    }
    out
}

/// Length in m of the straight pieces between `points`.
fn path_length(points: &[Vec3]) -> f64 {
    let piece = |w: &[Vec3]| {
        let v = sub(w[1], w[0]);
        dot(v, v).sqrt()
    };
    points.windows(2).map(piece).sum()
}

/// A loop with differential-mode current, e.g. the commutation loop on a board.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Loop {
    /// Enclosed area in m² (> 0). The diameter of a circle of this area is at most a fifth of the antenna
    /// distance and a tenth of the wavelength.
    pub area: f64,
    /// Height above the plane or the floor in m ([`MIN_HEIGHT`] to 4); `None`:
    /// [`AntennaSetup::default_height`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
}

impl Loop {
    /// Checks the ranges documented on the fields, without those that depend on distance and
    /// frequency ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        if !(self.area.is_finite() && self.area > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "the area of the loop must be finite and > 0 m², got {}",
                self.area
            )));
        }
        check_height("loop", self.height)
    }

    /// Diameter in m of a circle of the same area.
    pub fn diameter(&self) -> f64 {
        2.0 * (self.area / PI).sqrt()
    }

    /// Smallest antenna distance in m for which the loop is small enough.
    pub fn min_distance(&self) -> f64 {
        self.diameter() / LOOP_PER_DISTANCE
    }

    /// Highest frequency in Hz at which the loop is small: its diameter is a tenth of the wavelength.
    pub fn f_max(&self) -> f64 {
        LOOP_PER_WAVELENGTH * C_0 / self.diameter()
    }
}

fn in_range(what: &str, x: f64, min: f64, max: f64) -> Result<()> {
    if x.is_finite() && (min..=max).contains(&x) {
        return Ok(());
    }
    Err(Error::InvalidParameter(format!(
        "{what}: must be >= {min} and <= {max} m, got {x}"
    )))
}

fn check_height(what: &str, h: Option<f64>) -> Result<()> {
    h.map_or(Ok(()), |h| {
        in_range(&format!("height of the {what}"), h, MIN_HEIGHT, MAX_HEIGHT)
    })
}

/// Field strength per current over the frequency: the lowest and the highest of the calculated
/// cases, in dB(Ω/m) = dB(µV/m) − dB(µA).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transfer {
    /// Frequencies in Hz, ascending.
    pub f: Vec<f64>,
    /// Lowest case in dB(Ω/m).
    pub low: Vec<f64>,
    /// Highest case in dB(Ω/m).
    pub high: Vec<f64>,
}

/// Field strength of a current over the frequency.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FieldStrength {
    /// Frequencies in Hz, ascending.
    pub f: Vec<f64>,
    /// Lowest case in dBµV/m (RMS).
    pub low: Vec<f64>,
    /// Highest case in dBµV/m (RMS).
    pub high: Vec<f64>,
}

/// Distance of a field strength from a limit at one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FieldMargin {
    /// Frequency in Hz.
    pub f: f64,
    /// Field strength of the highest case in dBµV/m.
    pub level: f64,
    /// Limit in dBµV/m.
    pub limit: f64,
    /// `limit` − `level` in dB; negative above the limit.
    pub margin: f64,
}

impl FieldStrength {
    /// Distances of the highest case from `limit` (dBµV/m) at every frequency that it covers,
    /// ascending by margin.
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid limit.
    pub fn margins(&self, limit: &LimitLine) -> Result<Vec<FieldMargin>> {
        limit.validate()?;
        let mut out: Vec<FieldMargin> = self
            .f
            .iter()
            .zip(&self.high)
            .filter_map(|(&f, &level)| {
                limit.level_at(f).map(|limit| FieldMargin {
                    f,
                    level,
                    limit,
                    margin: limit - level,
                })
            })
            .collect();
        out.sort_by(|a, b| a.margin.total_cmp(&b.margin));
        Ok(out)
    }
}

/// Allowed current at one frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AllowedCurrent {
    /// Frequency in Hz.
    pub f: f64,
    /// Current in dBµA (RMS) at which the highest case reaches the limit: the cautious value.
    pub low: f64,
    /// Current in dBµA (RMS) at which even the lowest case reaches the limit.
    pub high: f64,
}

impl Transfer {
    /// `[low, high]` in dB(Ω/m) at `f` in Hz: straight between the calculated points over lg f; `None`
    /// outside them.
    pub fn at(&self, f: f64) -> Option<[f64; 2]> {
        let k = self.f.partition_point(|&x| x < f);
        if k < self.f.len() && self.f[k] == f {
            return Some([self.low[k], self.high[k]]);
        }
        if k == 0 || k == self.f.len() {
            return None;
        }
        let x = (f / self.f[k - 1]).ln() / (self.f[k] / self.f[k - 1]).ln();
        let mix = |v: &[f64]| v[k - 1] + x * (v[k] - v[k - 1]);
        Some([mix(&self.low), mix(&self.high)])
    }

    /// Field strength for the current `level` in dBµA (RMS) at the frequencies `f` in Hz (ascending; twice the same
    /// one is a step).
    ///
    /// The current runs straight over lg f between its points, so the result holds its frequencies and the
    /// calculated ones between them: a resonance of the cable between two points is not missed. For single
    /// lines (harmonics) this is the envelope. Frequencies outside the transfer are left out.
    ///
    /// Errors: [`Error::InvalidParameter`] for lists of different lengths, values that are not finite or
    /// frequencies that do not ascend.
    pub fn field(&self, f: &[f64], level: &[f64]) -> Result<FieldStrength> {
        let bad = |m: &str| Err(Error::InvalidParameter(format!("current spectrum: {m}")));
        if f.len() != level.len() {
            return bad("needs one level per frequency");
        }
        if !f.iter().chain(level).all(|x| x.is_finite()) || f.windows(2).any(|w| w[1] < w[0]) {
            return bad("needs finite levels and ascending frequencies");
        }
        let mut points = Vec::with_capacity(f.len() + self.f.len());
        for (k, (&f_1, &i_1)) in f.iter().zip(level).enumerate() {
            if k > 0 {
                let (f_0, i_0) = (f[k - 1], level[k - 1]);
                let from = self.f.partition_point(|&x| x <= f_0);
                for &x in self.f[from..].iter().take_while(|&&x| x < f_1) {
                    // A point at 0 Hz or below has no logarithm; the current is constant from there.
                    let part = if f_0 > 0.0 {
                        (x / f_0).ln() / (f_1 / f_0).ln()
                    } else {
                        1.0
                    };
                    points.push((x, i_0 + part * (i_1 - i_0)));
                }
            }
            points.push((f_1, i_1));
        }
        let mut out = FieldStrength::default();
        for (f, i) in points {
            if let Some([low, high]) = self.at(f) {
                out.f.push(f);
                out.low.push(low + i);
                out.high.push(high + i);
            }
        }
        Ok(out)
    }

    /// The currents at which the highest and the lowest case reach `limit` (dBµV/m), at every calculated
    /// frequency that the limit covers.
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid limit.
    pub fn allowed_current(&self, limit: &LimitLine) -> Result<Vec<AllowedCurrent>> {
        limit.validate()?;
        let cases = self.low.iter().zip(&self.high);
        Ok(self
            .f
            .iter()
            .zip(cases)
            .filter_map(|(&f, (&low, &high))| {
                limit.level_at(f).map(|l| AllowedCurrent {
                    f,
                    low: l - high,
                    high: l - low,
                })
            })
            .collect())
    }
}

/// `n` frequencies in Hz from [`F_MIN`] to [`F_MAX`], evenly spaced over lg f (count, at least 2).
pub fn frequencies(n: usize) -> Vec<f64> {
    let n = n.max(2);
    (0..n)
        .map(|k| match k {
            0 => F_MIN,
            k if k == n - 1 => F_MAX,
            k => F_MIN * (F_MAX / F_MIN).powf(k as f64 / (n - 1) as f64),
        })
        .collect()
}

fn check_frequencies(f: &[f64]) -> Result<()> {
    let eps = 1e-9;
    let range = F_MIN * (1.0 - eps)..=F_MAX * (1.0 + eps);
    if f.is_empty() || !f.iter().all(|x| range.contains(x)) || f.windows(2).any(|w| w[1] < w[0]) {
        return Err(Error::InvalidParameter(format!(
            "the radiated emission needs ascending frequencies from {F_MIN} to {F_MAX} Hz"
        )));
    }
    Ok(())
}

/// Element of a cable.
#[derive(Debug, Clone, Copy)]
struct Element {
    /// Middle in m.
    at: Vec3,
    /// Length and direction away from the converter in m.
    dl: Vec3,
    /// Way along the cable from its far end in m.
    d: f64,
}

/// Cuts the straight pieces between `points` into elements of at most `step` (m). `rest` is the way in m from the
/// last point to the far end of the cable.
fn elements(points: &[Vec3], rest: f64, step: f64) -> Vec<Element> {
    let mut out = Vec::new();
    let mut d = rest;
    for w in points.windows(2).rev() {
        let way = sub(w[1], w[0]);
        let length = dot(way, way).sqrt();
        let n = (length / step).ceil().max(1.0);
        for k in 0..n as usize {
            // From the end of the piece backwards.
            let x = (k as f64 + 0.5) / n;
            out.push(Element {
                at: [0, 1, 2].map(|c| w[1][c] - x * way[c]),
                dl: way.map(|c| c / n),
                d: d + x * length,
            });
        }
        d += length;
    }
    out
}

/// Directions that the antenna at `antenna` receives: horizontal across the line to the source at
/// x = y = 0, and vertical.
fn polarisations(antenna: Vec3) -> [Vec3; 2] {
    let r = antenna[0].hypot(antenna[1]);
    [[-antenna[1] / r, antenna[0] / r, 0.0], [0.0, 0.0, 1.0]]
}

/// Largest field in V/m per ampere at the positions of the antenna for each of `far_ends`. `parts` are the
/// elements of a cable, `length` its whole way in m with the pieces down to the plane; `ground` adds their images in an ideal plane at z = 0.
///
/// The currents of all far ends are sums of cos(kd) and sin(kd), so the field is calculated for these
/// two only.
fn largest_fields(
    f: f64,
    parts: &[Element],
    length: f64,
    far_ends: &[FarEnd],
    ground: bool,
    antennas: &[Vec3],
) -> Vec<f64> {
    let k = 2.0 * PI * f / C_0;
    let waves: Vec<(f64, f64)> = parts.iter().map(|p| (k * p.d).sin_cos()).collect();
    let mut out = vec![0.0; far_ends.len()];
    for &antenna in antennas {
        let directions = polarisations(antenna);
        // Field of the current cos(kd) and of sin(kd) for both polarisations.
        let mut sums = [[Complex::ZERO; 2]; 2];
        for (p, &(sin, cos)) in parts.iter().zip(&waves) {
            let mut add = |at: Vec3, dl: Vec3| {
                let r = sub(antenna, at);
                let [a, b] = element_terms(k, r);
                let along = dot(r, dl);
                for (sum, &e) in sums.iter_mut().zip(&directions) {
                    let z = a * dot(dl, e) - b * (along * dot(r, e));
                    sum[0] = sum[0] + z * cos;
                    sum[1] = sum[1] + z * sin;
                }
            };
            add(p.at, p.dl);
            if ground {
                // The image of a horizontal current is reversed, that of a vertical one is not
                // (Balanis, section 4.7).
                add([p.at[0], p.at[1], -p.at[2]], [-p.dl[0], -p.dl[1], p.dl[2]]);
            }
        }
        for (largest, end) in out.iter_mut().zip(far_ends) {
            for [cos, sin] in sums {
                let e = match end {
                    FarEnd::Low => cos.abs(),
                    // Relative to the largest current, which a cable below λ/4 has at the converter.
                    FarEnd::Open if k * length < 0.5 * PI => sin.abs() / (k * length).sin(),
                    FarEnd::Open => sin.abs(),
                    // e^(+jkd)
                    FarEnd::Matched => (cos + sin * Complex::new(0.0, 1.0)).abs(),
                };
                *largest = e.max(*largest);
            }
        }
    }
    out
}

/// Field strength per ampere of common-mode current of `cable` at the frequencies `f` in Hz
/// ([`F_MIN`] to [`F_MAX`], ascending).
///
/// The cases are every far end, every route on a test site, and the bench with and without its plane;
/// what `cable` states reduces them. A horizontal cable over a plane or a floor goes down to it at a far end that is
/// not open, and on the bench it also comes up from the plane at the converter. These short vertical pieces
/// radiate as much as the long horizontal one, which the plane partly cancels.
///
/// The scan of height and direction finds the largest field up to about 0.2 dB (at most 1.2 dB with a source high
/// above the floor and a short distance).
///
/// Errors: [`Error::InvalidParameter`] for a cable, a setup or frequencies out of range.
pub fn cable_transfer(cable: &Cable, setup: &AntennaSetup, f: &[f64]) -> Result<Transfer> {
    cable.validate()?;
    setup.validate()?;
    check_frequencies(f)?;
    let h = cable.height.unwrap_or(setup.default_height());
    let l = cable.length;
    let far_ends = match cable.far_end {
        Some(e) => vec![e],
        None => FAR_ENDS.to_vec(),
    };
    let routes = match (setup.site, cable.route) {
        (Site::Bench, _) => vec![Route::Horizontal],
        (_, Some(r)) => vec![r],
        _ => vec![Route::Horizontal, Route::Down],
    };
    transfer(f, |f| {
        let lambda = C_0 / f;
        let step = (lambda / PER_WAVELENGTH).min(setup.distance / PER_DISTANCE);
        let heights = setup.antenna_heights(lambda);
        let mut out = Vec::new();
        for &route in &routes {
            let antennas = positions(cable, setup, route, lambda, &heights);
            for &ground in setup.grounds() {
                let mut add = |points: &[Vec3], rest: f64, ends: &[FarEnd]| {
                    if ends.is_empty() {
                        return;
                    }
                    let parts = elements(points, rest, step);
                    let way = rest + path_length(points);
                    out.extend(largest_fields(f, &parts, way, ends, ground, &antennas));
                };
                if route == Route::Down {
                    let down = l.min(h);
                    add(&[[0.0, 0.0, h], [0.0, 0.0, h - down]], l - down, &far_ends);
                    continue;
                }
                if !ground {
                    let ends = [-0.5, 0.5].map(|s| [s * l, 0.0, h]);
                    add(&ends, 0.0, &far_ends);
                    continue;
                }
                let (open, closed): (Vec<_>, Vec<_>) =
                    far_ends.iter().partition(|&&e| e == FarEnd::Open);
                let path = |closed| horizontal_path(l, h, setup.site, closed);
                add(&path(false), 0.0, &open);
                add(&path(true), 0.0, &closed);
            }
        }
        out
    })
}

/// Antenna positions in m around a cable in the middle of which x = y = 0.
fn positions(
    cable: &Cable,
    setup: &AntennaSetup,
    route: Route,
    lambda: f64,
    heights: &[f64],
) -> Vec<Vec3> {
    let l = cable.length;
    let angles = match (setup.site, route) {
        (Site::TestSite, Route::Horizontal) => {
            // The lobes of a cable are about λ/L wide. An even number of steps holds the broadside.
            let n = 2 * (0.5 * PI / AZIMUTH_STEP.min(lambda / (8.0 * l))).ceil() as usize;
            (0..=n).map(|k| PI * k as f64 / n as f64).collect()
        }
        _ => vec![0.5 * PI],
    };
    let half = match route {
        Route::Horizontal => 0.5 * l,
        Route::Down => 0.0,
    };
    let mut out = Vec::with_capacity(angles.len() * heights.len());
    for a in angles {
        let r = setup.distance + half * a.cos().abs();
        out.extend(heights.iter().map(|&z| [r * a.cos(), r * a.sin(), z]));
    }
    out
}

/// Field strength per ampere of `source` at the frequencies `f` in Hz ([`F_MIN`] to [`F_MAX`], ascending). Frequencies
/// above [`Loop::f_max`] are left out.
///
/// The loop has the most unfavourable of three directions. The cases are the bench with and without its
/// plane; on a test site there is only one.
///
/// Errors: [`Error::InvalidParameter`] for a loop, a setup or frequencies out of range, and for a loop that
/// is not small against the distance or, at every frequency, against the wavelength.
pub fn loop_transfer(source: &Loop, setup: &AntennaSetup, f: &[f64]) -> Result<Transfer> {
    source.validate()?;
    setup.validate()?;
    check_frequencies(f)?;
    if source.min_distance() > setup.distance {
        return Err(Error::InvalidParameter(format!(
            "a loop of {} m² is too large for an antenna distance of {} m",
            source.area, setup.distance
        )));
    }
    let f: Vec<f64> = f.iter().copied().filter(|&f| f <= source.f_max()).collect();
    if f.is_empty() {
        return Err(Error::InvalidParameter(format!(
            "a loop of {} m² is not small against the wavelength",
            source.area
        )));
    }
    let h = source.height.unwrap_or(setup.default_height());
    let s = source.area;
    transfer(&f, |f| {
        let antennas: Vec<Vec3> = setup
            .antenna_heights(C_0 / f)
            .into_iter()
            .map(|z| [0.0, setup.distance, z])
            .collect();
        let mut out = Vec::new();
        for &ground in setup.grounds() {
            let mut best: f64 = 0.0;
            for m in [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]] {
                for &a in &antennas {
                    let mut e = loop_field(f, m, sub(a, [0.0, 0.0, h]));
                    if ground {
                        // The image of a horizontal magnetic dipole is not reversed, that of a vertical
                        // one is (Balanis, section 4.7).
                        let image = loop_field(f, [m[0], m[1], -m[2]], sub(a, [0.0, 0.0, -h]));
                        e = [0, 1, 2].map(|c| e[c] + image[c]);
                    }
                    for p in polarisations(a) {
                        let received = e[0] * p[0] + e[1] * p[1] + e[2] * p[2];
                        best = best.max(received.abs());
                    }
                }
            }
            out.push(best);
        }
        out
    })
}

/// Lowest and highest of the values `cases` (Ω/m) at every frequency, in dB(Ω/m).
fn transfer(f: &[f64], cases: impl Fn(f64) -> Vec<f64>) -> Result<Transfer> {
    let mut out = Transfer {
        f: f.to_vec(),
        low: Vec::with_capacity(f.len()),
        high: Vec::with_capacity(f.len()),
    };
    for &f in f {
        let v = cases(f);
        let low = v.iter().copied().fold(f64::INFINITY, f64::min);
        let high = v.iter().copied().fold(0.0, f64::max);
        if !(high.is_finite() && high > 0.0) {
            return Err(Error::NonFinite(format!("radiated emission at {f} Hz")));
        }
        let db = |x: f64| 20.0 * x.max(1e-12).log10();
        out.low.push(db(low));
        out.high.push(db(high));
    }
    Ok(out)
}

/// Level of the RMS current `i` (A, ≥ 0) in dBµA; at least [`super::LEVEL_FLOOR`].
pub fn dbua(i: f64) -> f64 {
    dbuv(i)
}

/// RMS current in A of the level `level` in dBµA: the inverse of [`dbua`].
pub fn from_dbua(level: f64) -> f64 {
    1e-6 * 10f64.powf(level / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distribution of the current is an assumption. NEC-2 (`tests/nec2/radiated_cable.py`) calculates it for a
    /// wire of 1 mm radius over an endless plane that is fed at the converter. The field per largest current then is, in
    /// dB(Ω/m), at 1 m from a cable of 1.5 m at 30, 50, 75, 100, 150, 200 and 300 MHz.
    ///
    /// Tolerance: 0.5 dB, and 5 dB where the field is near a minimum and small differences of the current
    /// decide: from 200 MHz on, the minima of the two wires lie at slightly different frequencies.
    #[test]
    fn way_of_a_cable_with_its_vertical_pieces() {
        let cable = Cable {
            far_end: Some(FarEnd::Low),
            ..Cable::new(1.5)
        };
        let way = |c: &Cable, s: AntennaSetup, m: f64| assert!((c.way(&s) - m).abs() < 1e-12);
        way(&cable, AntennaSetup::BENCH_1_M, 1.6);
        way(&cable, AntennaSetup::SITE_3_M, 2.3);
        let open = Cable {
            far_end: Some(FarEnd::Open),
            height: Some(1.0),
            ..cable
        };
        way(&open, AntennaSetup::BENCH_1_M, 2.5);
        way(&open, AntennaSetup::SITE_10_M, 1.5);
        let down = Cable {
            route: Some(Route::Down),
            ..cable
        };
        way(&down, AntennaSetup::SITE_3_M, 1.5);
    }

    #[test]
    fn current_distribution_of_nec2() {
        let nec = [
            (FarEnd::Low, [3.6, 10.0, 17.4, 21.2, 17.8, -15.4, 29.1]),
            (FarEnd::Open, [10.6, 9.5, 8.8, -1.6, 19.7, 4.8, 12.2]),
        ];
        let (h, x) = (BENCH_HEIGHT, 0.75);
        let points = [[-x, 0.0, 0.0], [-x, 0.0, h], [x, 0.0, h], [x, 0.0, 0.0]];
        let antenna = [[0.0, 1.0, BENCH_ANTENNA_HEIGHT]];
        for (end, want) in nec {
            let (points, way) = match end {
                FarEnd::Open => (&points[..3], 1.5 + h),
                _ => (&points[..], 1.5 + 2.0 * h),
            };
            for (f, want) in [30e6, 50e6, 75e6, 100e6, 150e6, 200e6, 300e6]
                .into_iter()
                .zip(want)
            {
                let parts = elements(points, 0.0, 0.02);
                let e = largest_fields(f, &parts, way, &[end], true, &antenna)[0];
                let got = 20.0 * e.log10();
                let tol = if f < 200e6 { 0.5 } else { 5.0 };
                assert!((got - want).abs() < tol, "{end:?} {f}: {got} {want}");
            }
        }
    }
}
