//! Non-linear semiconductor models of the detailed transient: MOSFET channel, voltage-dependent
//! capacitances, junction diode with reverse recovery.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// Absolute zero in °C.
const T_ZERO: f64 = -273.15;

/// Reference temperature of the 25 °C parameters in °C.
const T_REF: f64 = 25.0;

/// Smallest normalised overdrive of the soft-plus (dimensionless): below it the channel
/// current is constant at a value far under any leakage (e^−60 ≈ 1e-26 of the smoothing).
const U_MIN: f64 = -60.0;

/// Voltage in V below which the tail current of [`IgbtModel`] ceases.
const V_TAIL: f64 = 0.2;

fn bad(m: String) -> Error {
    Error::InvalidParameter(m)
}

fn positive(name: &str, v: f64, unit: &str) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(bad(format!("{name} must be finite and > 0 {unit}")))
    }
}

fn non_negative(name: &str, v: f64, unit: &str) -> Result<()> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(bad(format!("{name} must be finite and >= 0 {unit}")))
    }
}

fn finite(name: &str, v: f64, unit: &str) -> Result<()> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(bad(format!("{name} must be finite {unit}")))
    }
}

/// Junction temperature `t_j` (°C) finite and above absolute zero.
pub(super) fn check_t_j(t_j: f64) -> Result<()> {
    if t_j.is_finite() && t_j > T_ZERO {
        Ok(())
    } else {
        Err(bad(format!("t_j must be finite and > {T_ZERO} °C")))
    }
}

/// Soft-plus ln(1 + e^u) and its derivative, the logistic function.
fn softplus(u: f64) -> (f64, f64) {
    if u > 40.0 {
        (u, 1.0)
    } else {
        let e = u.exp();
        (e.ln_1p(), e / (1.0 + e))
    }
}

/// Differential capacitance C(v) from sampled points, as in the capacitance figure of a
/// datasheet.
///
/// C is linear between the points and constant outside them. Charge and energy are the exact
/// integrals of that C(v), so a device conserves charge whatever the step length. A
/// datasheet curve falls steeply at low voltage: sample it densely there (e.g. 0, 1, 2, 5, 10,
/// 20, 50 V …), linear interpolation between distant points overestimates a convex curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapacitanceCurve {
    /// (voltage in V, capacitance in F): voltages strictly increasing, capacitances ≥ 0 and
    /// finite, at least one point.
    pub points: Vec<(f64, f64)>,
}

impl CapacitanceCurve {
    /// A voltage-independent capacitance `c` (F, ≥ 0).
    pub fn constant(c: f64) -> Self {
        Self {
            points: vec![(0.0, c)],
        }
    }

    /// Checks the ranges documented on the field ([`Error::InvalidParameter`]).
    pub fn validate(&self, name: &str) -> Result<()> {
        if self.points.is_empty() {
            return Err(bad(format!("{name} needs at least one point")));
        }
        for &(v, c) in &self.points {
            finite(&format!("{name}: voltage"), v, "V")?;
            non_negative(&format!("{name}: capacitance"), c, "F")?;
        }
        if self.points.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err(bad(format!("{name}: voltages must be strictly increasing")));
        }
        Ok(())
    }

    /// Differential capacitance in F at `v` (V).
    ///
    /// Errors ([`Error::InvalidParameter`]): an invalid curve or `v` not finite.
    pub fn c(&self, v: f64) -> Result<f64> {
        self.checked(v, Self::at)
    }

    /// `f(v)` of a valid curve at a finite voltage; a value that overflows is an error too.
    fn checked(&self, v: f64, f: impl Fn(&Self, f64) -> f64) -> Result<f64> {
        self.validate("capacitance curve")?;
        finite("v", v, "V")?;
        let y = f(self, v);
        finite("value of the capacitance curve", y, "")?;
        Ok(y)
    }

    fn at(&self, v: f64) -> f64 {
        let p = &self.points;
        let k = p.partition_point(|&(x, _)| x <= v);
        if k == 0 {
            return p[0].1;
        }
        if k == p.len() {
            return p[k - 1].1;
        }
        let ((v0, c0), (v1, c1)) = (p[k - 1], p[k]);
        c0 + (c1 - c0) * (v - v0) / (v1 - v0)
    }

    /// ∫₀^v C(x)·x^m dx for m = 0 (charge) or 1 (energy).
    fn integral(&self, v: f64, m: i32) -> f64 {
        let (lo, hi, sign) = if v >= 0.0 {
            (0.0, v, 1.0)
        } else {
            (v, 0.0, -1.0)
        };
        // Segments of constant or linear C inside [lo, hi]; Simpson is exact for C·x^m (cubic).
        let mut sum = 0.0;
        let mut a = lo;
        let first = self.points.partition_point(|&(x, _)| x <= lo);
        let ends = self.points[first..].iter().map(|&(x, _)| x);
        for b in ends.take_while(|&x| x < hi).chain(std::iter::once(hi)) {
            let mid = 0.5 * (a + b);
            let f = |x: f64| self.at(x) * x.powi(m);
            sum += (b - a) / 6.0 * (f(a) + 4.0 * f(mid) + f(b));
            a = b;
        }
        sign * sum
    }

    /// Charge ∫₀^v C dv in C (negative for `v` < 0). Errors as [`CapacitanceCurve::c`].
    pub fn charge(&self, v: f64) -> Result<f64> {
        self.checked(v, |c, v| c.integral(v, 0))
    }

    /// Stored energy ∫₀^v C·v dv in J (≥ 0). Errors as [`CapacitanceCurve::c`].
    pub fn energy(&self, v: f64) -> Result<f64> {
        self.checked(v, |c, v| c.integral(v, 1))
    }
}

/// Reverse-recovery test point of a datasheet, input of [`Recovery::from_datasheet`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RecoveryPoint {
    /// Forward current before the commutation, I_F in A (> 0).
    pub i_f: f64,
    /// Slope of the falling current, −di/dt in A/s (> 0).
    pub di_dt: f64,
    /// Reverse-recovery charge Q_rr in C (> 0), without the charge of the junction
    /// capacitance (wide-bandgap datasheets often give the sum of both).
    pub q_rr: f64,
    /// Peak reverse-recovery current I_RM in A (> 0).
    pub i_rm: f64,
}

/// Charge storage of a junction diode, model of Lauritzen and Ma ("A simple diode model with
/// reverse recovery", IEEE Trans. Power Electron. 6(2), 1991):
///
/// i = (q_E − q_M)/T_M,  dq_M/dt = i − q_M/τ,  q_E = (τ + T_M)·i_dc(v),
///
/// with the stored charge q_M and the static characteristic i_dc(v). In steady state i = i_dc
/// and q_M = τ·i. After a commutation (q_E = 0) the current decays with the time constant
/// τ_rr = τ·T_M/(τ + T_M).
///
/// τ and T_M do not depend on the junction temperature. Q_rr of silicon and SiC body diodes
/// rises with it, often to twice the value from 25 to 150 °C: take the test point at the
/// temperature of interest, else E_on and E_rec are too low at a hot junction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Recovery {
    /// Carrier lifetime τ in s (> 0).
    pub tau: f64,
    /// Transit time T_M in s (> 0).
    pub t_m: f64,
}

impl Recovery {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        positive("recovery.tau", self.tau, "s")?;
        positive("recovery.t_m", self.t_m, "s")
    }

    /// τ and T_M from a datasheet test point.
    ///
    /// With a current ramp i = I_F − a·t the stored charge is q_M(t) = τ·i + a·τ²·(1 −
    /// e^(−t/τ)). The diode blocks when q_E = 0, i.e. q_M = T_M·I_RM, at t₁ = (I_F + I_RM)/a:
    ///
    /// I_RM = a·(τ − τ_rr)·(1 − e^(−t₁/τ)),
    ///
    /// and the current then decays with τ_rr, so Q_rr = I_RM²/(2a) + I_RM·τ_rr. The second
    /// equation gives τ_rr, the first τ (bisection), and T_M = τ·τ_rr/(τ − τ_rr).
    ///
    /// Errors ([`Error::InvalidParameter`]): a value out of range, or Q_rr ≤ I_RM²/(2a) (the
    /// triangle up to the peak alone holds more charge than Q_rr: the four values do not
    /// belong together).
    pub fn from_datasheet(p: &RecoveryPoint) -> Result<Self> {
        positive("i_f", p.i_f, "A")?;
        positive("di_dt", p.di_dt, "A/s")?;
        positive("q_rr", p.q_rr, "C")?;
        positive("i_rm", p.i_rm, "A")?;
        let a = p.di_dt;
        let tau_rr = p.q_rr / p.i_rm - p.i_rm / (2.0 * a);
        if tau_rr <= 0.0 {
            return Err(bad(format!(
                "q_rr = {} C must be larger than i_rm²/(2·di_dt) = {} C",
                p.q_rr,
                p.i_rm * p.i_rm / (2.0 * a)
            )));
        }
        let t1 = (p.i_f + p.i_rm) / a;
        // Rises from 0 at τ = τ_rr to a·t₁ − … = I_F + I_RM > I_RM for τ → ∞.
        let peak = |tau: f64| a * (tau - tau_rr) * -(-t1 / tau).exp_m1();
        let (mut lo, mut hi) = (tau_rr, 2.0 * tau_rr);
        for _ in 0..200 {
            if peak(hi) >= p.i_rm {
                break;
            }
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if peak(mid) < p.i_rm {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let tau = 0.5 * (lo + hi);
        let r = Self {
            tau,
            t_m: tau * tau_rr / (tau - tau_rr),
        };
        r.validate()?;
        Ok(r)
    }
}

/// Junction diode: static characteristic, junction capacitance and reverse recovery. Used as
/// the body diode of a [`MosfetModel`] and as a diode of its own.
///
/// The static characteristic is the piecewise-linear one of the loss models (threshold V_F0
/// plus slope resistance r_F) with a rounded corner:
///
/// i_dc(v) = (s/r_F)·ln(1 + e^((v − V_F0)/s)),
///
/// i → (v − V_F0)/r_F for v ≫ V_F0 and → 0 below it, smooth with the corner width s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiodeModel {
    /// Threshold voltage V_F0 at 25 °C in V (≥ 0).
    pub v_f0: f64,
    /// Absolute temperature coefficient of V_F0 in V/K (usually < 0).
    pub v_f0_tc: f64,
    /// Slope resistance r_F at 25 °C in Ω (> 0).
    pub r_f: f64,
    /// Relative temperature coefficient of r_F in 1/K.
    pub r_f_tc: f64,
    /// Corner width s in V (> 0), e.g. 0.05.
    pub v_smooth: f64,
    /// Junction capacitance against the reverse voltage in V. Leave it `None` for the body
    /// diode of a MOSFET, whose capacitance is part of C_DS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_j: Option<CapacitanceCurve>,
    /// Charge storage; `None` for a diode without recovery (Schottky).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery: Option<Recovery>,
}

impl DiodeModel {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        non_negative("diode.v_f0", self.v_f0, "V")?;
        finite("diode.v_f0_tc", self.v_f0_tc, "V/K")?;
        positive("diode.r_f", self.r_f, "Ω")?;
        finite("diode.r_f_tc", self.r_f_tc, "1/K")?;
        positive("diode.v_smooth", self.v_smooth, "V")?;
        if let Some(c) = &self.c_j {
            c.validate("diode.c_j")?;
        }
        self.recovery.map_or(Ok(()), |r| r.validate())
    }

    /// The characteristic at junction temperature `t_j` (°C).
    pub(super) fn at(&self, t_j: f64) -> Result<DiodeAt> {
        self.validate()?;
        check_t_j(t_j)?;
        let dt = t_j - T_REF;
        let d = DiodeAt {
            v_f0: self.v_f0 + self.v_f0_tc * dt,
            r_f: self.r_f * (1.0 + self.r_f_tc * dt),
            s: self.v_smooth,
            recovery: self.recovery,
        };
        positive("diode.r_f at t_j", d.r_f, "Ω")?;
        non_negative("diode.v_f0 at t_j", d.v_f0, "V")?;
        Ok(d)
    }

    /// Static forward current in A at forward voltage `v` (V) and junction temperature `t_j`
    /// (°C).
    pub fn static_current(&self, v: f64, t_j: f64) -> Result<f64> {
        finite("v", v, "V")?;
        let i = self.at(t_j)?.static_iv(v).0;
        finite("diode current", i, "A")?;
        Ok(i)
    }

    /// Static forward voltage in V at forward current `i` (A, > 0) and junction temperature
    /// `t_j` (°C), the inverse of [`DiodeModel::static_current`]: v = V_F0 + s·ln(e^(i·r_F/s) −
    /// 1).
    pub fn static_voltage(&self, i: f64, t_j: f64) -> Result<f64> {
        positive("i", i, "A")?;
        let d = self.at(t_j)?;
        // ln(e^x − 1) = x + ln(1 − e^−x), which does not overflow.
        let x = i * d.r_f / d.s;
        Ok(d.v_f0 + d.s * (x + (-(-x).exp_m1()).ln()))
    }
}

/// [`DiodeModel`] at one junction temperature.
#[derive(Debug, Clone, Copy)]
pub(super) struct DiodeAt {
    v_f0: f64,
    r_f: f64,
    s: f64,
    pub recovery: Option<Recovery>,
}

impl DiodeAt {
    /// Static current (A) and its derivative (S) at forward voltage `v` (V).
    pub fn static_iv(&self, v: f64) -> (f64, f64) {
        let (y, dy) = softplus((v - self.v_f0) / self.s);
        (self.s / self.r_f * y, dy / self.r_f)
    }
}

/// MOSFET (or e-mode GaN HEMT) for the detailed transient, with parameters that a datasheet
/// gives.
///
/// **Channel.** Alpha-power law (Sakurai & Newton, "Alpha-power law MOSFET model and its
/// applications to CMOS inverter delay and other formulas", IEEE J. Solid-State Circuits
/// 25(2), 1990) with the overdrive V_ov = V_GS − V_th:
///
/// - I_sat = k·V_ov^α, V_DSsat = K_v·V_ov^(α/2),
/// - V_DS < V_DSsat: I_D = I_sat·(2 − V_DS/V_DSsat)·(V_DS/V_DSsat)·(1 + λ·V_DS),
/// - V_DS ≥ V_DSsat: I_D = I_sat·(1 + λ·V_DS).
///
/// With `dibl` = σ > 0 the threshold falls with the drain voltage, V_ov = V_GS − V_th + σ·V_DS.
///
/// α = 2 is the square law, smaller values describe short-channel and wide-bandgap devices.
/// K_v is not an input: it follows from R_DS(on), because the slope at V_DS → 0 is
/// 2·I_sat/V_DSsat. The model therefore has exactly the datasheet's R_DS(on) at V_GS = `v_gs_on`
/// and at every junction temperature. The whole resistance is in the channel: with a large
/// share of the drift region (high-voltage silicon) R_DS(on) at other gate voltages and V_DSsat
/// are approximate. V_ov is rounded at the threshold with a soft-plus of
/// width `v_smooth` (subthreshold region). For V_DS < 0 drain and source change roles (third
/// quadrant: V_GD controls the channel), which also gives the reverse conduction of a GaN HEMT
/// without body diode.
///
/// **Temperature.** V_th linear, k ∝ (T/298.15 K)^(−m) (mobility), R_DS(on) linear as in
/// [`crate::losses::MosfetParams`]. The junction temperature is constant during a run
/// (nanoseconds to microseconds).
///
/// **Capacitances.** C_GS constant, C_GD(V_DG) and C_DS(V_DS) as curves. The datasheet measures
/// C_rss = C_GD, C_oss = C_GD + C_DS and C_iss = C_GS + C_GD at V_GS = 0
/// ([`MosfetModel::set_datasheet_capacitances`]). For V_DG < 0 (switch on) the curve keeps its value at
/// its first point; give points at negative voltage if the gate charge above the Miller
/// plateau has to be exact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosfetModel {
    /// Threshold voltage V_th of the power law at 25 °C in V (finite). It is the voltage
    /// extrapolated from the transfer characteristic ([`transfer_from_points`]), usually above the
    /// datasheet V_GS(th), which is measured at a few mA.
    pub v_th: f64,
    /// Temperature coefficient of V_th in V/K (usually < 0).
    pub v_th_tc: f64,
    /// Transfer coefficient k at 25 °C in A/V^α (> 0).
    pub k: f64,
    /// Exponent α of the transfer characteristic (dimensionless, 1 ≤ α ≤ 2).
    pub alpha: f64,
    /// Mobility exponent m of k(T) (dimensionless, finite).
    pub mobility_exp: f64,
    /// Channel-length modulation λ in 1/V (≥ 0).
    pub lambda: f64,
    /// Fall of the threshold voltage per volt of V_DS in V/V (≥ 0), 0 for none: drain-induced
    /// barrier lowering, V_th(V_DS) = V_th − σ·V_DS. Short-channel SiC MOSFETs have some mV/V,
    /// volts at the bus voltage: the gate discharges further before the current falls, which
    /// raises E_off, the more the larger the gate resistance. It also makes a parasitic turn-on
    /// of the blocking device likelier, which raises E_rec. The law is linear without a limit,
    /// while real devices flatten at high V_DS: choose σ for the bus voltage of interest. `v_th` is the value for V_DS → 0; the
    /// transfer characteristic of the datasheet at V_DS = 10 V or 20 V is close to it. The
    /// datasheet does not give σ. The rise of the Miller plateau over the gate charge, divided by
    /// V_DS, is an upper estimate; better is to fit the E_off of the datasheet at one point.
    #[serde(default)]
    pub dibl: f64,
    /// Width of the rounded corner at the threshold in V (> 0), e.g. 0.1.
    pub v_smooth: f64,
    /// Gate voltage at which `r_ds_on_25` is given, in V (> V_th).
    pub v_gs_on: f64,
    /// R_DS(on) at 25 °C and `v_gs_on` in Ω (> 0).
    pub r_ds_on_25: f64,
    /// Relative temperature coefficient of R_DS(on) in 1/K.
    pub r_ds_on_tc: f64,
    /// Gate-source capacitance C_GS in F (> 0).
    pub c_gs: f64,
    /// Gate-drain capacitance C_GD against V_DG. C_GD and C_DS must not both be 0 F.
    pub c_gd: CapacitanceCurve,
    /// Drain-source capacitance C_DS against V_DS.
    pub c_ds: CapacitanceCurve,
    /// Internal gate resistance in Ω (≥ 0).
    pub r_g_int: f64,
    /// Body diode; `None` for a GaN HEMT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<DiodeModel>,
}

/// One row of the capacitance figure of a datasheet, for
/// [`MosfetModel::set_datasheet_capacitances`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CapacitancePoint {
    /// Drain-source voltage in V (≥ 0, V_GS = 0).
    pub v_ds: f64,
    /// Input capacitance C_iss in F.
    pub c_iss: f64,
    /// Output capacitance C_oss in F.
    pub c_oss: f64,
    /// Reverse transfer capacitance C_rss in F.
    pub c_rss: f64,
}

/// Threshold voltage V_th (V) and transfer coefficient k (A/V^α) of [`MosfetModel`] from two
/// points (V_GS in V, I_D in A) of the transfer characteristic in saturation and a given α:
/// (I₂/I₁)^(1/α) = (V₂ − V_th)/(V₁ − V_th).
///
/// With λ > 0 divide the currents by (1 + λ·V_DS) of the measurement first; else k is too large
/// by that factor (6 % at λ = 0.003 1/V and 20 V).
///
/// Errors ([`Error::InvalidParameter`]): α outside [1, 2], currents not > 0, or the points not
/// strictly increasing in both values.
pub fn transfer_from_points(alpha: f64, p1: (f64, f64), p2: (f64, f64)) -> Result<(f64, f64)> {
    check_alpha(alpha)?;
    finite("V_GS", p1.0, "V").and(finite("V_GS", p2.0, "V"))?;
    positive("I_D", p1.1, "A").and(positive("I_D", p2.1, "A"))?;
    if p2.0 <= p1.0 || p2.1 <= p1.1 {
        return Err(bad(
            "transfer points must rise in V_GS and in I_D".to_string()
        ));
    }
    let r = (p2.1 / p1.1).powf(1.0 / alpha);
    let v_th = (r * p1.0 - p2.0) / (r - 1.0);
    let k = p2.1 / (p2.0 - v_th).powf(alpha);
    finite("V_th", v_th, "V")?;
    positive("k", k, "A/V^α")?;
    Ok((v_th, k))
}

fn check_alpha(alpha: f64) -> Result<()> {
    if (1.0..=2.0).contains(&alpha) {
        Ok(())
    } else {
        Err(bad(format!("alpha must be in [1, 2], got {alpha}")))
    }
}

impl MosfetModel {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        finite("v_th", self.v_th, "V")?;
        finite("v_th_tc", self.v_th_tc, "V/K")?;
        positive("k", self.k, "A/V^α")?;
        check_alpha(self.alpha)?;
        finite("mobility_exp", self.mobility_exp, "")?;
        non_negative("lambda", self.lambda, "1/V")?;
        non_negative("dibl", self.dibl, "V/V")?;
        positive("v_smooth", self.v_smooth, "V")?;
        finite("v_gs_on", self.v_gs_on, "V")?;
        positive("r_ds_on_25", self.r_ds_on_25, "Ω")?;
        finite("r_ds_on_tc", self.r_ds_on_tc, "1/K")?;
        positive("c_gs", self.c_gs, "F")?;
        self.c_gd.validate("c_gd")?;
        self.c_ds.validate("c_ds")?;
        let some = |c: &CapacitanceCurve| c.points.iter().any(|p| p.1 > 0.0);
        if !(some(&self.c_gd) || some(&self.c_ds)) {
            return Err(bad(
                "c_gd and c_ds must not both be 0 F: v_ds could jump".into()
            ));
        }
        non_negative("r_g_int", self.r_g_int, "Ω")?;
        self.body.as_ref().map_or(Ok(()), DiodeModel::validate)
    }

    /// Sets C_GS, C_GD and C_DS from the datasheet capacitances: C_GD = C_rss, C_DS = C_oss −
    /// C_rss, and C_GS = C_iss − C_rss at the highest voltage of the figure, where the
    /// datasheet value is closest to constant.
    ///
    /// Errors ([`Error::InvalidParameter`]): no points, voltages negative or not strictly
    /// increasing, or C_rss above C_oss or C_iss.
    pub fn set_datasheet_capacitances(&mut self, points: &[CapacitancePoint]) -> Result<()> {
        let last = points
            .last()
            .ok_or_else(|| bad("capacitance figure needs at least one point".into()))?;
        if let Some(p) = points
            .iter()
            .find(|p| !(p.v_ds >= 0.0 && p.c_rss <= p.c_oss && p.c_rss < p.c_iss))
        {
            return Err(bad(format!(
                "v_ds must be >= 0 V, C_rss <= C_oss and < C_iss (at v_ds = {} V)",
                p.v_ds
            )));
        }
        let c_gd = CapacitanceCurve {
            points: points.iter().map(|p| (p.v_ds, p.c_rss)).collect(),
        };
        let c_ds = CapacitanceCurve {
            points: points.iter().map(|p| (p.v_ds, p.c_oss - p.c_rss)).collect(),
        };
        c_gd.validate("c_rss")?;
        c_ds.validate("c_oss - c_rss")?;
        positive("c_iss - c_rss", last.c_iss - last.c_rss, "F")?;
        self.c_gs = last.c_iss - last.c_rss;
        self.c_gd = c_gd;
        self.c_ds = c_ds;
        Ok(())
    }

    /// The channel at junction temperature `t_j` (°C).
    pub(super) fn channel(&self, t_j: f64) -> Result<Channel> {
        self.validate()?;
        check_t_j(t_j)?;
        let dt = t_j - T_REF;
        let r_on = self.r_ds_on_25 * (1.0 + self.r_ds_on_tc * dt);
        positive("r_ds_on at t_j", r_on, "Ω")?;
        let mut ch = Channel {
            v_th: self.threshold_voltage(0.0, t_j),
            k: self.k * ((t_j - T_ZERO) / (T_REF - T_ZERO)).powf(-self.mobility_exp),
            k_v: 1.0,
            alpha: self.alpha,
            lambda: self.lambda,
            dibl: self.dibl,
            s: self.v_smooth,
        };
        if self.v_gs_on - ch.v_th <= 0.0 {
            return Err(bad(format!(
                "v_gs_on = {} V must be above the threshold voltage {} V at t_j = {t_j} °C",
                self.v_gs_on, ch.v_th
            )));
        }
        // V_DSsat(v_gs_on) = 2·I_sat·R_DS(on); saturation() returns V_ov^(α/2) for K_v = 1.
        let sat = ch.saturation(self.v_gs_on);
        ch.k_v = 2.0 * sat.i * r_on / sat.v;
        Ok(ch)
    }

    /// Threshold voltage of the transfer characteristic in V at the drain-source voltage `v_ds`
    /// (V, ≥ 0: in reverse drain and source change places) and the junction temperature `t_j` (°C): V_th(T_j) − σ·V_DS with σ = `dibl`. It is the
    /// extrapolated one of the model, above the V_GS(th) that datasheets give at a few mA.
    pub fn threshold_voltage(&self, v_ds: f64, t_j: f64) -> f64 {
        self.v_th + self.v_th_tc * (t_j - T_REF) - self.dibl * v_ds
    }

    /// Static drain current in A (without body diode) at `v_gs`, `v_ds` (V) and junction
    /// temperature `t_j` (°C).
    pub fn channel_current(&self, v_gs: f64, v_ds: f64, t_j: f64) -> Result<f64> {
        finite("v_gs", v_gs, "V").and(finite("v_ds", v_ds, "V"))?;
        let i = self.channel(t_j)?.current(v_gs, v_ds).i;
        finite("channel current", i, "A")?;
        Ok(i)
    }

    /// Static drain-source voltage in V at which the device (channel and body diode) carries the
    /// drain current `i_d` (A, negative for reverse conduction) with the gate at `v_gs` (V) and
    /// the junction at `t_j` (°C), and the current of the body diode in A.
    ///
    /// Errors ([`Error::InvalidParameter`]): the channel cannot carry `i_d` (saturation, or a
    /// device that is off and has no body diode).
    pub fn static_v_ds(&self, i_d: f64, v_gs: f64, t_j: f64) -> Result<(f64, f64)> {
        finite("i_d", i_d, "A").and(finite("v_gs", v_gs, "V"))?;
        let ch = self.channel(t_j)?;
        let body = match &self.body {
            Some(b) => Some(b.at(t_j)?),
            None => None,
        };
        let i_body = |v: f64| body.map_or(0.0, |b| b.static_iv(-v).0);
        // Rises monotonically with v.
        let i = |v: f64| ch.current(v_gs, v).i - i_body(v);
        let sign = if i_d >= 0.0 { 1.0 } else { -1.0 };
        let mut far = 1.0;
        while sign * i(sign * far) < sign * i_d {
            far *= 2.0;
            if far > 1e5 {
                return Err(bad(format!(
                    "the device cannot carry {i_d} A at v_gs = {v_gs} V"
                )));
            }
        }
        let (mut lo, mut hi) = (0.0, far);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if sign * i(sign * mid) < sign * i_d {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let v = sign * 0.5 * (lo + hi);
        Ok((v, i_body(v)))
    }

    /// Saturation voltage V_DSsat in V of the channel at `v_gs` (V) and `t_j` (°C), for V_DS → 0
    /// (without [`MosfetModel::dibl`], which raises it by a few mV).
    pub(super) fn v_ds_sat(&self, v_gs: f64, t_j: f64) -> Result<f64> {
        Ok(self.channel(t_j)?.saturation(v_gs).v)
    }

    /// Output charge Q_oss = ∫₀^v (C_GD + C_DS) dv in C at V_GS = 0 and drain-source voltage `v`
    /// (V). Errors as [`CapacitanceCurve::c`].
    pub fn q_oss(&self, v: f64) -> Result<f64> {
        Ok(self.c_gd.charge(v)? + self.c_ds.charge(v)?)
    }

    /// Energy E_oss = ∫₀^v (C_GD + C_DS)·v dv in J stored in the output capacitance at V_GS = 0
    /// and drain-source voltage `v` (V). Errors as [`CapacitanceCurve::c`].
    pub fn e_oss(&self, v: f64) -> Result<f64> {
        Ok(self.c_gd.energy(v)? + self.c_ds.energy(v)?)
    }
}

/// IGBT for the detailed transient, with parameters that a datasheet gives.
///
/// **Current.** An IGBT is a MOSFET that drives the base of a bipolar transistor (B. J. Baliga,
/// *Fundamentals of Power Semiconductor Devices*, ch. 9). Its static characteristic is that of the
/// MOSFET behind a junction:
///
/// ```text
/// I_s = I_mos(V_GE, v'),     v' = s·ln(1 + e^((V_CE − V_CE0)/s))
/// ```
///
/// with the channel law of [`MosfetModel`]: the transfer characteristic, and V_CE0 + r_CE·I in
/// saturation. The part `tail_fraction` = κ of the current is carried by the charge Q in the
/// base and follows with the time constant τ:
///
/// ```text
/// dQ/dt = κ·I_s − Q/τ,     I_C = (1 − κ)·I_s + Q/τ
/// ```
///
/// In the steady state I_C = I_s. When the gate cuts the channel at turn-off, the collector
/// current falls at once to κ·I and then decays with τ: the tail current (A. R. Hefner,
/// "An investigation of the drive circuit requirements for the power insulated gate bipolar
/// transistor (IGBT)", IEEE Trans. Power Electronics 6(2), 1991, describes both phases). Read κ
/// and τ from the turn-off waveform of the data sheet. The tail does not depend on the voltage or
/// the junction temperature here, and there is no tail for V_CE < 0.
///
/// **Capacitances and gate**: as for the MOSFET, with C_GE, C_GC and C_CE.
///
/// **Diode**: the antiparallel diode of the package, at the same junction temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IgbtModel {
    /// Transfer characteristic, capacitances and gate resistance, and the slope resistance r_CE as
    /// its R_DS(on) with its temperature coefficient; drain = collector, source = emitter. Its
    /// `body` must be `None`.
    pub mos: MosfetModel,
    /// Threshold voltage V_CE0 of the output characteristic at 25 °C in V (> 0).
    pub v_ce0: f64,
    /// Temperature coefficient of V_CE0 in V/K.
    pub v_ce0_tc: f64,
    /// Width s of the rounded corner at V_CE0 in V (> 0).
    pub v_ce_smooth: f64,
    /// Part κ of the current that flows on as tail current (dimensionless, 0 ≤ κ < 1).
    pub tail_fraction: f64,
    /// Time constant τ of the tail current in s (> 0).
    pub tail_tau: f64,
    /// Antiparallel diode.
    pub diode: Option<DiodeModel>,
}

impl IgbtModel {
    /// IGBT with the channel, capacitances and slope resistance `mos`, the threshold voltage `v_ce0`
    /// in V and a tail of the part `tail_fraction` with the time constant `tail_tau` in s; V_CE0
    /// independent of the temperature, corner width 50 mV, no diode.
    pub fn new(mos: MosfetModel, v_ce0: f64, tail_fraction: f64, tail_tau: f64) -> Self {
        Self {
            mos,
            v_ce0,
            v_ce0_tc: 0.0,
            v_ce_smooth: 0.05,
            tail_fraction,
            tail_tau,
            diode: None,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        self.mos.validate()?;
        if self.mos.body.is_some() {
            return Err(bad(
                "IGBT: the MOSFET part must not have a body diode; use the field diode".into(),
            ));
        }
        positive("v_ce0", self.v_ce0, "V")?;
        finite("v_ce0_tc", self.v_ce0_tc, "V/K")?;
        positive("v_ce_smooth", self.v_ce_smooth, "V")?;
        positive("tail_tau", self.tail_tau, "s")?;
        if !(0.0..1.0).contains(&self.tail_fraction) {
            return Err(bad(format!(
                "tail_fraction must be in [0, 1), got {}",
                self.tail_fraction
            )));
        }
        self.diode.as_ref().map_or(Ok(()), DiodeModel::validate)
    }

    /// The IGBT at junction temperature `t_j` (°C).
    pub(super) fn at(&self, t_j: f64) -> Result<(Channel, Bipolar)> {
        self.validate()?;
        let ch = self.mos.channel(t_j)?;
        let v_ce0 = self.v_ce0 + self.v_ce0_tc * (t_j - T_REF);
        positive("v_ce0 at t_j", v_ce0, "V")?;
        let b = Bipolar {
            v_ce0,
            s: self.v_ce_smooth,
            kappa: self.tail_fraction,
            tau: self.tail_tau,
        };
        Ok((ch, b))
    }

    /// Static collector current in A (without diode) at `v_ge`, `v_ce` (V) and junction temperature
    /// `t_j` (°C).
    pub fn collector_current(&self, v_ge: f64, v_ce: f64, t_j: f64) -> Result<f64> {
        finite("v_ge", v_ge, "V").and(finite("v_ce", v_ce, "V"))?;
        let (ch, b) = self.at(t_j)?;
        let i = b.static_current(&ch, v_ge, v_ce).i;
        finite("collector current", i, "A")?;
        Ok(i)
    }
}

/// Bipolar part of an [`IgbtModel`] at one junction temperature.
#[derive(Debug, Clone, Copy)]
pub(super) struct Bipolar {
    v_ce0: f64,
    s: f64,
    pub kappa: f64,
    pub tau: f64,
}

impl Bipolar {
    /// Static current I_s and its derivatives.
    pub fn static_current(&self, ch: &Channel, v_ge: f64, v_ce: f64) -> ChannelCurrent {
        let (y, dy) = softplus((v_ce - self.v_ce0) / self.s);
        let c = ch.current(v_ge, self.s * y);
        ChannelCurrent {
            g_ds: c.g_ds * dy,
            ..c
        }
    }

    /// Part of Q/τ that flows at the collector-emitter voltage `v` (V), and its derivative (1/V):
    /// 1 − exp(−(v/0.2 V)²) for v > 0. The channel conducts only from V_CE0 on, where it is 1.
    pub fn tail(&self, v: f64) -> (f64, f64) {
        if v <= 0.0 {
            return (0.0, 0.0);
        }
        let x = v / V_TAIL;
        let e = (-x * x).exp();
        (1.0 - e, 2.0 * x / V_TAIL * e)
    }

    /// Collector current with its derivatives and the charge Q (C) at the end of a stage of length
    /// `dh` (s) with the charge history `hist` (C): Q = hist + dh·(κ·I_s − Q/τ) solved for Q.
    pub fn stage(&self, ch: &Channel, v: [f64; 2], hist: f64, dh: f64) -> (ChannelCurrent, f64) {
        let s = self.static_current(ch, v[0], v[1]);
        let decay = 1.0 + dh / self.tau;
        let q = (hist + dh * self.kappa * s.i) / decay;
        let (g, dg) = self.tail(v[1]);
        let k = 1.0 - self.kappa + dh * self.kappa / (decay * self.tau) * g;
        let i = ChannelCurrent {
            i: (1.0 - self.kappa) * s.i + q / self.tau * g,
            g_m: k * s.g_m,
            g_ds: k * s.g_ds + q / self.tau * dg,
        };
        (i, q)
    }
}

/// Saturation current (A) and voltage (V) with their derivatives by V_GS.
struct Saturation {
    i: f64,
    di: f64,
    v: f64,
    dv: f64,
}

/// A current (A) with its derivatives (S) by V_GS and V_DS.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ChannelCurrent {
    pub i: f64,
    pub g_m: f64,
    pub g_ds: f64,
}

/// [`MosfetModel`] channel at one junction temperature.
#[derive(Debug, Clone, Copy)]
pub(super) struct Channel {
    pub v_th: f64,
    k: f64,
    k_v: f64,
    alpha: f64,
    lambda: f64,
    dibl: f64,
    s: f64,
}

impl Channel {
    fn saturation(&self, v_gs: f64) -> Saturation {
        let u = (v_gs - self.v_th) / self.s;
        let (y, dy) = softplus(u.max(U_MIN));
        let dy = if u < U_MIN { 0.0 } else { dy };
        let v_ov = self.s * y;
        let i = self.k * v_ov.powf(self.alpha);
        let v = self.k_v * v_ov.powf(0.5 * self.alpha);
        // d(V_ov^a)/dV_GS = a·V_ov^a/V_ov·V_ov′: finite for V_ov → 0, where V_ov′/V_ov → 1/s.
        let rel = dy / v_ov;
        Saturation {
            i,
            di: self.alpha * i * rel,
            v,
            dv: 0.5 * self.alpha * v * rel,
        }
    }

    /// Drain current for v_ds ≥ 0.
    fn forward(&self, v_gs: f64, v_ds: f64) -> ChannelCurrent {
        // V_th − σ·V_DS is the same as V_GS + σ·V_DS.
        let sat = self.saturation(v_gs + self.dibl * v_ds);
        let m = 1.0 + self.lambda * v_ds;
        let x = v_ds / sat.v;
        let (f, df) = if x < 1.0 {
            (x * (2.0 - x), 2.0 * (1.0 - x))
        } else {
            (1.0, 0.0)
        };
        let i0 = sat.i * f;
        // ∂x/∂V_GS = −x·V_sat′/V_sat; x is only used where df ≠ 0, i.e. x < 1.
        let dx = if df > 0.0 { -x * sat.dv / sat.v } else { 0.0 };
        let g_m = (sat.di * f + sat.i * df * dx) * m;
        let g_f = if df > 0.0 {
            sat.i * df / sat.v * m
        } else {
            0.0
        };
        ChannelCurrent {
            i: i0 * m,
            g_m,
            g_ds: g_f + i0 * self.lambda + self.dibl * g_m,
        }
    }

    /// Drain current (A) and derivatives at `v_gs`, `v_ds` (V); drain and source change roles
    /// for `v_ds` < 0: I(V_GS, V_DS) = −I(V_GD, V_SD).
    pub fn current(&self, v_gs: f64, v_ds: f64) -> ChannelCurrent {
        if v_ds >= 0.0 {
            return self.forward(v_gs, v_ds);
        }
        let r = self.forward(v_gs - v_ds, -v_ds);
        ChannelCurrent {
            i: -r.i,
            g_m: -r.g_m,
            g_ds: r.g_m + r.g_ds,
        }
    }
}
