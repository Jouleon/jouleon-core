//! Design of the digital PI or PID voltage controller of a buck or boost converter: the
//! controller gains from the power stage, the sampling period and the computation delay, with
//! the stability margins of the result.
//!
//! # Plant
//!
//! The model is the small-signal discrete-time model of a converter with a uniformly sampled
//! PWM (D. Maksimović and R. Zane, "Small-Signal Discrete-Time Modeling of Digitally Controlled
//! PWM Converters", *IEEE Trans. Power Electron.* 22(6), 2007). It is not an averaged model: it
//! is the exact linearisation of the switched converter from one sampling instant to the next.
//! With the states x = (i_L, v_C), the on-interval D·T (matrices A₁, b₁) and the off-interval
//! (A₂, b₂):
//!
//! ```text
//! x̂[n+1] = Φ·x̂[n] + γ·d̂[n]        Φ = exp(A₂·(1−D)·T)·exp(A₁·D·T)
//! γ = T·exp(A₂·(1−D)·T)·((A₁−A₂)·X(D·T) + b₁ − b₂)
//! ```
//!
//! X(D·T) is the periodic steady state at the trailing edge, the only edge that the duty cycle
//! moves. The computation delay and a duty that is held for several PWM periods are whole
//! numbers of periods, as in [`super::control`], so they add states and no approximation.
//!
//! # Controller
//!
//! With e = v_ref − v_out at each sample k (sampling period t_s):
//!
//! ```text
//! integral[k] = integral[k−1] + ki·t_s·e[k]
//! slope[k]    = slope[k−1] + ((v[k] − v[k−1])/t_s − slope[k−1])·t_s/(t_f + t_s)
//! d[k]        = integral[k] + kp·e[k] − kd·slope[k]
//! ```
//!
//! # Choice of the gains
//!
//! Among all gains that keep the wanted margins ([`DesignTarget`]) in every operating point, the
//! design takes the one with the smallest time-weighted error Σ t·|v̂_out| (criterion ITAE:
//! D. Graham and R. C. Lathrop, *Trans. AIEE* 72(2), 1953; the constrained formulation follows
//! K. J. Åström and T. Hägglund, *Advanced PID Control*, ISA 2006, ch. 6 and 7). It punishes a
//! slow recovery as well as a long ringing. Two disturbances count, each with its own run: a step
//! of the load current by half of `i_out`, and a step of the duty cycle by a tenth of its
//! operating value, as a 10 % change of the input voltage causes. Without the second one a
//! converter with little resistance would get almost no integral part, because its output voltage
//! hardly depends on the load.
//!
//! A resonance peak of the loop gain above the crossover is kept below 0.9, or it has to keep the
//! phase margin and the largest crossover frequency itself. Otherwise the best design would often
//! sit exactly where the peak touches 1, and a slightly larger loop gain would add a crossover
//! with a much smaller phase margin.
//!
//! # Limits
//!
//! Continuous conduction (or a synchronous rectifier), trailing-edge PWM with the sample at the
//! start of a PWM period, no dead time, a resistive load, and small signals: a duty cycle at its
//! limit during a large load step is not part of the model. The switching ripple has to be small: when
//! the output voltage at the sampling instants is more than 10 % away from `v_out`, the functions
//! return an error. Whether the converter is in continuous conduction is not checked; compare the
//! smallest load with [`ControlPlant::i_out_ccm`] when it has a diode. Check the result with
//! [`super::Circuit::switching_transient_controlled`].

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use crate::{Error, Result};

/// Largest computation delay of [`ControlPlant::t_delay`] in sampling periods (count).
const MAX_DELAY: f64 = 10.0;

/// Largest number of PWM periods per sampling period (count).
const MAX_PERIODS_PER_SAMPLE: f64 = 100.0;

/// Relative tolerance of "a whole number of PWM periods" (dimensionless).
const WHOLE: f64 = 1e-6;

/// Longest simulated recovery after the load step (samples).
const MAX_STEPS: usize = 20_000;

/// Largest deviation of the output voltage at the sampling instants from `v_out` in the steady
/// state, relative to `v_out` (dimensionless): beyond it the ripple is not small and the duty
/// cycle of the average balance is not the operating point.
const MAX_RIPPLE: f64 = 0.1;

/// Logarithmically spaced frequencies for the margins: in the search and for the figures (count).
const COARSE: usize = 300;
const FINE: usize = 3000;

/// Loop gain from which on a resonance peak counts as a crossover in the design (dimensionless).
const NEAR_CROSSOVER: f64 = 0.9;

/// Power stage of a [`ControlPlant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PlantKind {
    /// Buck converter; the duty cycle is that of the high-side switch. Also the output stage of
    /// a transformer-coupled buck (forward, push-pull, full bridge), with the voltage behind the
    /// transformer as `v_in` and the ripple frequency of the inductor as `f_sw`.
    Buck,
    /// Boost converter; the duty cycle is that of the low-side switch.
    Boost,
}

/// The converter that the controller acts on, and the timing of the control loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ControlPlant {
    /// Power stage.
    pub kind: PlantKind,
    /// Input voltage in V (> 0).
    pub v_in: f64,
    /// Output voltage in V (> 0; below `v_in` for a buck, above for a boost).
    pub v_out: f64,
    /// Load current in A (> 0) of a load resistor `v_out`/`i_out`.
    pub i_out: f64,
    /// Inductance in H (> 0).
    pub l: f64,
    /// Output capacitance in F (> 0).
    pub c: f64,
    /// Series resistance of the inductor current path in Ω (≥ 0): winding plus switch.
    #[serde(default)]
    pub r_l: f64,
    /// Series resistance of the output capacitor in Ω (≥ 0).
    #[serde(default)]
    pub r_esr: f64,
    /// Switching frequency in Hz (> 0).
    pub f_sw: f64,
    /// Sampling period in s: a whole number (1 to 100) of PWM periods.
    pub t_sample: f64,
    /// Time from a sample until its duty cycle can act, in s (0 to 10 sampling periods); it acts
    /// from the next start of a PWM period on.
    pub t_delay: f64,
}

/// Form of the controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlLaw {
    /// Proportional and integral part.
    Pi,
    /// Proportional, integral and filtered derivative part.
    Pid,
}

/// Gains of the control law in the [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControlGains {
    /// Proportional gain in 1/V (duty cycle per volt; ≥ 0).
    pub kp: f64,
    /// Integral gain in 1/(V·s) (> 0).
    pub ki: f64,
    /// Derivative gain in s/V (≥ 0; 0 for a PI controller).
    #[serde(default)]
    pub kd: f64,
    /// Time constant of the derivative filter in s (≥ 0; without effect when `kd` = 0).
    #[serde(default)]
    pub t_f: f64,
}

/// What a design has to keep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DesignTarget {
    /// Smallest phase margin in ° (0 < φ < 90).
    pub phase_margin_deg: f64,
    /// Smallest gain margin as a factor of the loop gain (dimensionless, > 1; 2 is 6 dB).
    pub gain_margin: f64,
    /// Largest crossover frequency in Hz (> 0).
    pub f_c_max: f64,
    /// Largest maximum sensitivity max|1/(1 + L)| (dimensionless, > 1).
    pub m_s_max: f64,
    /// Smallest load current in A (0 ≤ i ≤ [`ControlPlant::i_out`]). The margins hold there
    /// too: with less load the output filter is damped less. With a diode instead of a synchronous
    /// rectifier the design does not hold below [`ControlPlant::i_out_ccm`]; this is not checked.
    pub i_out_min: f64,
    /// Time constant of the derivative filter in s (≥ 0) of a PID controller.
    pub t_f: f64,
}

impl DesignTarget {
    /// Usual targets for `plant`: phase margin 60°, gain margin 2 (6 dB), maximum sensitivity 2,
    /// crossover up to a tenth of the sampling frequency, the load of the plant only, and a
    /// derivative filter of half a sampling period.
    pub fn new(plant: &ControlPlant) -> Self {
        Self {
            phase_margin_deg: 60.0,
            gain_margin: 2.0,
            f_c_max: 0.1 / plant.t_sample,
            m_s_max: 2.0,
            i_out_min: plant.i_out,
            t_f: 0.5 * plant.t_sample,
        }
    }

    fn validate(&self, plant: &ControlPlant) -> Result<()> {
        let bad = |m: &str| Err(Error::InvalidParameter(m.into()));
        if !(self.phase_margin_deg > 0.0 && self.phase_margin_deg < 90.0) {
            return bad("phase_margin_deg must be between 0 and 90 degrees");
        }
        if !(self.gain_margin > 1.0 && self.gain_margin.is_finite()) {
            return bad("gain_margin must be a factor > 1");
        }
        if !(self.f_c_max > 0.0 && self.f_c_max.is_finite()) {
            return bad("f_c_max must be > 0 Hz");
        }
        if !(self.m_s_max > 1.0 && self.m_s_max.is_finite()) {
            return bad("m_s_max must be > 1");
        }
        if !(self.i_out_min >= 0.0 && self.i_out_min <= plant.i_out) {
            return bad("i_out_min must be between 0 A and i_out");
        }
        if !(self.t_f >= 0.0 && self.t_f.is_finite()) {
            return bad("t_f must be >= 0 s");
        }
        Ok(())
    }

    /// Whether the margins of a stable loop keep this target, also at a resonance peak just
    /// below the crossover.
    fn kept(&self, m: &Margins) -> bool {
        m.m_s <= self.m_s_max
            && m.f_crossover.is_some_and(|f| f <= self.f_c_max)
            && m.phase.is_some_and(|x| x >= self.phase_margin_deg)
            && m.gain.is_none_or(|x| x >= self.gain_margin)
            && m.near
                .iter()
                .all(|&(f, phase)| f <= self.f_c_max && phase >= self.phase_margin_deg)
    }
}

/// Stability and speed of a control loop, for small signals around one operating point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoopFigures {
    /// Load current of the operating point in A.
    pub i_out: f64,
    /// Whether all poles of the closed loop are inside the unit circle. The figures below only
    /// mean something for a stable loop. A pole on the unit circle, within the rounding error,
    /// counts as unstable.
    pub stable: bool,
    /// Highest frequency in Hz where the loop gain is 1; `None`: no such frequency below half the
    /// sampling frequency.
    pub f_crossover: Option<f64>,
    /// Smallest distance of the phase from −180° in ° over all crossovers; `None` without one.
    pub phase_margin_deg: Option<f64>,
    /// Smallest factor on the loop gain (dimensionless, > 1) that makes the loop oscillate;
    /// `None`: no such factor.
    pub gain_margin: Option<f64>,
    /// Maximum sensitivity max|1/(1 + L)| (dimensionless): the inverse of the smallest distance
    /// of the loop gain from −1.
    pub m_s: f64,
    /// Largest deviation of the output voltage at the sampling instants after a step of the load
    /// current, per ampere of the step, in V/A, as a magnitude: more load gives a dip, less load
    /// a peak. `None` for an unstable loop.
    pub deviation_per_ampere: Option<f64>,
    /// Time after that step until the deviation stays below 10 % of its largest value, in s, up
    /// to the next sampling instant.
    /// `None` when it does not within the simulated time, or for an unstable loop.
    pub t_recovery: Option<f64>,
}

/// Result of [`ControlPlant::design`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ControlDesign {
    /// The gains, rounded to three significant digits (the figures are those of the rounded
    /// gains).
    pub gains: ControlGains,
    /// Figures at [`ControlPlant::i_out`].
    pub full_load: LoopFigures,
    /// Figures at [`DesignTarget::i_out_min`].
    pub min_load: LoopFigures,
}

type Vec2 = [f64; 2];
type Mat2 = [[f64; 2]; 2];

fn mul_vec(a: &Mat2, x: Vec2) -> Vec2 {
    [
        a[0][0] * x[0] + a[0][1] * x[1],
        a[1][0] * x[0] + a[1][1] * x[1],
    ]
}

fn add(a: Vec2, b: Vec2) -> Vec2 {
    [a[0] + b[0], a[1] + b[1]]
}

fn dot(a: Vec2, b: Vec2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// ẋ = a·x + b·1 + e·i_d in one switching interval, with the output voltage v = c·x (the direct
/// share of the load step i_d in v is the same in all intervals).
#[derive(Debug, Clone, Copy)]
struct Interval {
    a: Mat2,
    b: Vec2,
    e: Vec2,
    c: Vec2,
}

/// Solution over a time: x(t) = f·x(0) + g·1 + h·i_d.
#[derive(Debug, Clone, Copy)]
struct Step {
    f: Mat2,
    g: Vec2,
    h: Vec2,
}

impl Step {
    const IDENTITY: Step = Step {
        f: [[1.0, 0.0], [0.0, 1.0]],
        g: [0.0; 2],
        h: [0.0; 2],
    };

    /// `self` followed by `next`.
    fn then(&self, next: &Step) -> Step {
        let col = |j: usize| mul_vec(&next.f, [self.f[0][j], self.f[1][j]]);
        let (p, q) = (col(0), col(1));
        Step {
            f: [[p[0], q[0]], [p[1], q[1]]],
            g: add(mul_vec(&next.f, self.g), next.g),
            h: add(mul_vec(&next.f, self.h), next.h),
        }
    }
}

impl Interval {
    /// Exact solution over `t` (s): Taylor series of the matrix exponential of the system
    /// extended by its constant inputs, with scaling and squaring.
    fn step(&self, t: f64) -> Step {
        let norm = self
            .a
            .iter()
            .map(|r| (r[0].abs() + r[1].abs()) * t)
            .fold(0.0, f64::max);
        // The states have different units, so the norm is only a guide; 2⁻⁵ leaves the
        // remainder of the series far below the rounding error.
        let halvings = (norm.max(1e-300).log2().ceil() + 5.0).clamp(0.0, 200.0) as i32;
        let dt = t / 2f64.powi(halvings);
        // Columns: the two states, the constant input and the load step.
        let mut sum = Step::IDENTITY;
        let mut columns = [[1.0, 0.0], [0.0, 1.0], self.b, self.e];
        for (j, column) in columns.iter_mut().enumerate() {
            // Term k of a state column is (A·dt)^k/k!, of an input column (A·dt)^(k−1)·b·dt/k!.
            let mut term = *column;
            let first = if j < 2 {
                1
            } else {
                term = [term[0] * dt, term[1] * dt];
                2
            };
            *column = term;
            for k in first..24 {
                let x = mul_vec(&self.a, term);
                term = [x[0] * dt / k as f64, x[1] * dt / k as f64];
                *column = add(*column, term);
            }
        }
        sum.f = [
            [columns[0][0], columns[1][0]],
            [columns[0][1], columns[1][1]],
        ];
        sum.g = columns[2];
        sum.h = columns[3];
        for _ in 0..halvings {
            sum = sum.then(&sum);
        }
        sum
    }
}

/// The plant from sample to sample:
/// x\[k+1\] = f·x\[k\] + new·d\[k−a\] + old·d\[k−a−1\] + load·i_d, v = c·x + r·i_d.
#[derive(Debug, Clone)]
struct Sampled {
    t_s: f64,
    f: Mat2,
    new: Vec2,
    old: Vec2,
    load: Vec2,
    c: Vec2,
    r: f64,
    /// Whole sampling periods of delay (count).
    a: usize,
    /// Numerator and denominator of the transfer function from the duty cycle to the output
    /// voltage in z, highest power first.
    num: Vec<f64>,
    den: Vec<f64>,
    /// |Gain at zero frequency| in V.
    gain: f64,
    /// Characteristic angular frequency of the output filter in rad/s.
    omega_0: f64,
    /// Frequencies of a resonance peak in Hz, for the frequency grid.
    peak: Vec<f64>,
    /// Duty cycle of the operating point (dimensionless).
    d: f64,
    /// Samples until a load step has settled without a controller (count).
    settle: usize,
}

impl ControlPlant {
    /// Plant without parasitic resistances that is sampled once per PWM period, with one period
    /// of computation delay. Units: V, V, A, H, F, Hz.
    pub fn new(
        kind: PlantKind,
        v_in: f64,
        v_out: f64,
        i_out: f64,
        l: f64,
        c: f64,
        f_sw: f64,
    ) -> Self {
        Self {
            kind,
            v_in,
            v_out,
            i_out,
            l,
            c,
            r_l: 0.0,
            r_esr: 0.0,
            f_sw,
            t_sample: 1.0 / f_sw,
            t_delay: 1.0 / f_sw,
        }
    }

    /// Checks the ranges documented on the fields.
    ///
    /// Errors: [`Error::InvalidParameter`].
    pub fn validate(&self) -> Result<()> {
        for (name, x) in [
            ("v_in", self.v_in),
            ("v_out", self.v_out),
            ("i_out", self.i_out),
            ("l", self.l),
            ("c", self.c),
            ("f_sw", self.f_sw),
            ("t_sample", self.t_sample),
        ] {
            if !(x > 0.0 && x.is_finite()) {
                return Err(Error::InvalidParameter(format!("{name} must be > 0")));
            }
        }
        for (name, x) in [
            ("r_l", self.r_l),
            ("r_esr", self.r_esr),
            ("t_delay", self.t_delay),
        ] {
            if !(x >= 0.0 && x.is_finite()) {
                return Err(Error::InvalidParameter(format!("{name} must be >= 0")));
            }
        }
        let bad = |m: &str| Err(Error::InvalidParameter(m.into()));
        match self.kind {
            PlantKind::Buck if self.v_out >= self.v_in => {
                return bad("a buck converter needs v_out < v_in")
            }
            PlantKind::Boost if self.v_out <= self.v_in => {
                return bad("a boost converter needs v_out > v_in")
            }
            _ => {}
        }
        let n = self.t_sample * self.f_sw;
        if (n - n.round()).abs() > WHOLE * n || !(1.0 - WHOLE..=100.5).contains(&n) {
            return Err(Error::InvalidParameter(format!(
                "t_sample must be a whole number (1 to {MAX_PERIODS_PER_SAMPLE}) of PWM periods 1/f_sw"
            )));
        }
        if self.t_delay > MAX_DELAY * self.t_sample * (1.0 + WHOLE) {
            return Err(Error::InvalidParameter(format!(
                "t_delay must be at most {MAX_DELAY} sampling periods"
            )));
        }
        self.duty_at(self.i_out).map(|_| ())
    }

    /// Duty cycle (dimensionless) of the operating point, with the voltage drop at `r_l`
    /// (current ripple neglected).
    ///
    /// Errors: [`Error::InvalidParameter`] when the converter cannot reach `v_out`.
    pub fn duty(&self) -> Result<f64> {
        self.validate()?;
        self.duty_at(self.i_out)
    }

    /// Average balance of the inductor voltage. Buck: d·V_in = V_o + r_l·I_o. Boost with
    /// d' = 1 − d and I_L = I_o/d': d'²·V_o − d'·V_in + r_l·I_o = 0, the larger root.
    fn duty_at(&self, i_out: f64) -> Result<f64> {
        let drop = self.r_l * i_out;
        let d = match self.kind {
            PlantKind::Buck => (self.v_out + drop) / self.v_in,
            PlantKind::Boost => {
                let q = self.v_in * self.v_in - 4.0 * self.v_out * drop;
                if q > 0.0 {
                    1.0 - (self.v_in + q.sqrt()) / (2.0 * self.v_out)
                } else {
                    1.0
                }
            }
        };
        if d > 0.0 && d < 1.0 {
            Ok(d)
        } else {
            Err(Error::InvalidParameter(
                "the converter cannot reach v_out: the voltage drop at r_l is too large".into(),
            ))
        }
    }

    /// Load current in A below which a converter with a diode instead of a synchronous rectifier
    /// leaves continuous conduction (ideal components: half the inductor current ripple, for a
    /// boost times 1 − d). This design does not hold below it.
    pub fn i_out_ccm(&self) -> Result<f64> {
        self.validate()?;
        Ok(match self.kind {
            PlantKind::Buck => {
                self.v_out * (1.0 - self.v_out / self.v_in) / (2.0 * self.l * self.f_sw)
            }
            PlantKind::Boost => {
                let off = self.v_in / self.v_out;
                off * self.v_in * (1.0 - off) / (2.0 * self.l * self.f_sw)
            }
        })
    }

    /// State equations with the main switch on or off. Node equation of the output with the
    /// conductance g of the load, the current i_x that the converter delivers and the load step
    /// i_d: i_C = i_x − g·v − i_d and v = v_C + r_esr·i_C.
    fn interval(&self, on: bool, i_out: f64) -> Interval {
        let g = i_out / self.v_out;
        // Whether the inductor is connected to the output (o) and to the source (s).
        let (o, s) = match (self.kind, on) {
            (PlantKind::Buck, true) => (1.0, 1.0),
            (PlantKind::Buck, false) => (1.0, 0.0),
            (PlantKind::Boost, true) => (0.0, 1.0),
            (PlantKind::Boost, false) => (1.0, 1.0),
        };
        let k = 1.0 / (1.0 + self.r_esr * g);
        // v = k·(v_C + r_esr·(o·i_L − i_d))
        let c = [k * self.r_esr * o, k];
        let direct = -k * self.r_esr;
        Interval {
            a: [
                [-(self.r_l + o * c[0]) / self.l, -o * c[1] / self.l],
                [(o - g * c[0]) / self.c, -g * c[1] / self.c],
            ],
            b: [s * self.v_in / self.l, 0.0],
            e: [-o * direct / self.l, (-1.0 - g * direct) / self.c],
            c,
        }
    }

    /// Linearisation from sample to sample at the load current `i_out` (A).
    fn sampled(&self, i_out: f64) -> Result<Sampled> {
        let d = self.duty_at(i_out)?;
        let period = 1.0 / self.f_sw;
        let (on, off) = (self.interval(true, i_out), self.interval(false, i_out));
        let (s_on, s_off) = (on.step(d * period), off.step((1.0 - d) * period));
        let whole = s_on.then(&s_off);
        // Periodic steady state x = f·x + g at the period start.
        let m = [
            [1.0 - whole.f[0][0], -whole.f[0][1]],
            [-whole.f[1][0], 1.0 - whole.f[1][1]],
        ];
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if !(det.is_finite() && det != 0.0) {
            return Err(Error::SingularMatrix);
        }
        let x0 = [
            (m[1][1] * whole.g[0] - m[0][1] * whole.g[1]) / det,
            (m[0][0] * whole.g[1] - m[1][0] * whole.g[0]) / det,
        ];
        let ripple = dot(off.c, x0) / self.v_out - 1.0;
        if ripple.is_nan() || ripple.abs() > MAX_RIPPLE {
            return Err(Error::InvalidParameter(format!(
                "the voltage ripple is too large for this design: in the steady state the output \
                 voltage at the sampling instants is {:.1} % away from v_out; check l, c, r_esr \
                 and f_sw",
                100.0 * ripple
            )));
        }
        let edge = add(mul_vec(&s_on.f, x0), s_on.g);
        let slope = |i: &Interval| add(mul_vec(&i.a, edge), i.b);
        let (p, q) = (slope(&on), slope(&off));
        let kick = [(p[0] - q[0]) * period, (p[1] - q[1]) * period];
        let gamma = mul_vec(&s_off.f, kick);

        // The duty cycle of sample k acts from PWM period `delay` after it on.
        let n = (self.t_sample * self.f_sw).round() as usize;
        let delay = (self.t_delay * self.f_sw * (1.0 - WHOLE) - WHOLE)
            .ceil()
            .max(0.0) as usize;
        let (a, b) = (delay / n, delay % n);
        let mut all = Step::IDENTITY;
        let (mut old, mut new) = ([0.0; 2], [0.0; 2]);
        for j in 0..n {
            all = all.then(&whole);
            old = mul_vec(&whole.f, old);
            new = mul_vec(&whole.f, new);
            if j < b {
                old = add(old, gamma);
            } else {
                new = add(new, gamma);
            }
        }

        // c·(z·I − F)⁻¹·γ = c·((z − tr F)·I + F)·γ/det(z·I − F); the sample is taken right
        // before the turn-on edge, so c is that of the off-interval.
        let (f, c) = (all.f, off.c);
        let trace = f[0][0] + f[1][1];
        let det_f = f[0][0] * f[1][1] - f[0][1] * f[1][0];
        let part = |g: Vec2| {
            let cg = dot(c, g);
            [cg, dot(c, mul_vec(&f, g)) - trace * cg]
        };
        let (pn, po) = (part(new), part(old));
        let num = vec![pn[0], pn[1] + po[0], po[1]];
        let mut den = vec![1.0, -trace, det_f];
        den.resize(3 + a + 1, 0.0);

        let one = den.iter().sum::<f64>();
        let gain = (num.iter().sum::<f64>() / one).abs();
        let off_share = match self.kind {
            PlantKind::Buck => 1.0,
            PlantKind::Boost => 1.0 - d,
        };
        let omega_0 = off_share / (self.l * self.c).sqrt();
        // Poles z = ρ·e^(±jθ) or real.
        let disc = trace * trace - 4.0 * det_f;
        let (rho, theta) = if disc < 0.0 {
            (det_f.sqrt(), (-disc).sqrt().atan2(trace))
        } else {
            let (p, q) = ((trace + disc.sqrt()) / 2.0, (trace - disc.sqrt()) / 2.0);
            (p.abs().max(q.abs()), 0.0)
        };
        let finite = num.iter().chain(&den).chain(&all.h).all(|x| x.is_finite());
        if !(finite && gain.is_finite() && gain > 0.0 && rho.is_finite()) {
            return Err(Error::NonFinite("discrete model of the converter".into()));
        }
        let t_s = n as f64 * period;
        // Half the width of the resonance peak in rad/s.
        let width = -rho.min(1.0).ln() / t_s;
        let mut peak = Vec::new();
        if theta > 0.0 {
            let w = theta / t_s;
            for k in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0] {
                peak.push((w - k * width) / (2.0 * PI));
                peak.push((w + k * width) / (2.0 * PI));
            }
        }
        // ln(10⁻⁴) = −9.2: the free ringing is down to 0.01 %.
        let settle = (9.2 / (width * t_s)).clamp(200.0, MAX_STEPS as f64) as usize;
        Ok(Sampled {
            t_s,
            f,
            new,
            old,
            load: all.h,
            c,
            r: off_direct(self, i_out),
            a,
            num,
            den,
            gain,
            omega_0,
            peak,
            d,
            settle,
        })
    }

    /// Gains for this plant that keep `target`, at the load current of the plant and at
    /// [`DesignTarget::i_out_min`], and recover as fast and with as little ringing as possible
    /// after a load step (see the [module docs](self)). The same input always gives the same
    /// gains.
    ///
    /// Errors: [`Error::InvalidParameter`] for values out of range and when no controller of
    /// this form keeps the target (a PI controller at a weakly damped output filter: use a PID
    /// controller or a smaller margin).
    pub fn design(&self, law: ControlLaw, target: &DesignTarget) -> Result<ControlDesign> {
        self.validate()?;
        target.validate(self)?;
        let mut plants = vec![self.sampled(self.i_out)?];
        if target.i_out_min < self.i_out {
            plants.push(self.sampled(target.i_out_min)?);
        }
        // The coarse grid of the search can miss a detail of a loop gain. The figures of the result
        // decide; if they miss the target, the search runs again with the fine grid.
        for points in [COARSE, FINE] {
            let Some(gains) = search(&plants, self.i_out, law, target, points) else {
                continue;
            };
            let kept = plants
                .iter()
                .all(|p| target.kept(&OpenLoop::new(p, &gains).margins(&p.grid(&gains, FINE))));
            if kept {
                return Ok(ControlDesign {
                    gains,
                    full_load: self.analyse(&gains, self.i_out)?,
                    min_load: self.analyse(&gains, target.i_out_min)?,
                });
            }
        }
        Err(Error::InvalidParameter(format!(
            "no {} controller keeps a phase margin of {}°, a gain margin of {} and a maximum \
             sensitivity of {} here; {}",
            match law {
                ControlLaw::Pi => "PI",
                ControlLaw::Pid => "PID",
            },
            target.phase_margin_deg,
            target.gain_margin,
            target.m_s_max,
            match law {
                ControlLaw::Pi =>
                    "use a PID controller, a smaller margin, more damping of the output filter or \
                     a larger smallest load",
                ControlLaw::Pid =>
                    "use a smaller margin, a shorter delay or sampling period, or a larger \
                     smallest load",
            }
        )))
    }

    /// Stability margins and recovery of the loop with given gains at the load current `i_out`
    /// in A (≥ 0).
    ///
    /// Errors: [`Error::InvalidParameter`] for values out of range.
    pub fn analyse(&self, gains: &ControlGains, i_out: f64) -> Result<LoopFigures> {
        self.validate()?;
        for (name, x) in [
            ("i_out", i_out),
            ("kp", gains.kp),
            ("ki", gains.ki),
            ("kd", gains.kd),
            ("t_f", gains.t_f),
        ] {
            if !(x >= 0.0 && x.is_finite()) {
                return Err(Error::InvalidParameter(format!("{name} must be >= 0")));
            }
        }
        if gains.ki == 0.0 {
            return Err(Error::InvalidParameter("ki must be > 0".into()));
        }
        let plant = self.sampled(i_out)?;
        let open = OpenLoop::new(&plant, gains);
        let margins = open.margins(&plant.grid(gains, FINE));
        let stable = open.stable();
        let recovery =
            stable.then(|| plant.recovery(gains, (1.0, 0.0), 4 * plant.settle, f64::INFINITY));
        let figures = LoopFigures {
            i_out,
            stable,
            f_crossover: margins.f_crossover,
            phase_margin_deg: margins.phase,
            gain_margin: margins.gain,
            m_s: margins.m_s,
            deviation_per_ampere: recovery.as_ref().map(|r| r.peak),
            t_recovery: recovery.and_then(|r| r.time),
        };
        if figures.m_s.is_finite() {
            Ok(figures)
        } else {
            Err(Error::NonFinite("loop gain of the controller".into()))
        }
    }
}

/// Direct share of the load step in the output voltage, −r_esr/(1 + r_esr·g) in Ω.
fn off_direct(p: &ControlPlant, i_out: f64) -> f64 {
    -p.r_esr / (1.0 + p.r_esr * i_out / p.v_out)
}

/// Complex number as (re, im).
type C64 = (f64, f64);

fn c_mul(a: C64, b: C64) -> C64 {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn c_div(a: C64, b: C64) -> C64 {
    let n = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / n, (a.1 * b.0 - a.0 * b.1) / n)
}

fn eval(p: &[f64], z: C64) -> C64 {
    p.iter().fold((0.0, 0.0), |acc, &k| {
        let y = c_mul(acc, z);
        (y.0 + k, y.1)
    })
}

fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// Loop gain L(z) = num/den, highest power first.
struct OpenLoop {
    num: Vec<f64>,
    den: Vec<f64>,
    t_s: f64,
}

struct Margins {
    f_crossover: Option<f64>,
    phase: Option<f64>,
    gain: Option<f64>,
    m_s: f64,
    /// Resonance peaks of the loop gain between [`NEAR_CROSSOVER`] and 1: frequency in Hz and
    /// distance of the phase from −180° in °.
    near: Vec<(f64, f64)>,
}

impl OpenLoop {
    fn new(plant: &Sampled, g: &ControlGains) -> Self {
        let t = plant.t_s;
        // Proportional and integral part: (kp·(z − 1) + ki·t_s·z)/(z − 1).
        let mut num = vec![g.kp + g.ki * t, -g.kp];
        let mut den = vec![1.0, -1.0];
        if g.kd > 0.0 {
            // Derivative part: kd·(α/t_s)·(z − 1)/(z − 1 + α), α = t_s/(t_f + t_s).
            let alpha = t / (g.t_f + t);
            let (pole, k) = ([1.0, alpha - 1.0], g.kd * alpha / t);
            num = poly_mul(&num, &pole);
            den = poly_mul(&den, &pole);
            for (n, s) in num.iter_mut().zip([1.0, -2.0, 1.0]) {
                *n += k * s;
            }
        }
        Self {
            num: poly_mul(&num, &plant.num),
            den: poly_mul(&den, &plant.den),
            t_s: t,
        }
    }

    /// Loop gain at the frequency `f` (Hz).
    fn at(&self, f: f64) -> C64 {
        let w = 2.0 * PI * f * self.t_s;
        let z = (w.cos(), w.sin());
        c_div(eval(&self.num, z), eval(&self.den, z))
    }

    /// Schur–Cohn test of the closed loop den + num: all roots inside the unit circle
    /// (E. I. Jury, *Theory and Application of the z-Transform Method*, Wiley 1964, ch. 3).
    fn stable(&self) -> bool {
        let mut p = self.den.clone();
        let shift = p.len() - self.num.len();
        for (i, n) in self.num.iter().enumerate() {
            p[shift + i] += n;
        }
        while p.len() > 1 {
            let n = p.len() - 1;
            let k = p[n] / p[0];
            if k.is_nan() || k.abs() >= 1.0 {
                return false;
            }
            p = (0..n).map(|i| p[i] - k * p[n - i]).collect();
        }
        true
    }

    /// Margins from the sorted frequencies `grid` (Hz). Crossings are refined between the
    /// neighbouring points, and so are the extrema of the loop gain and of the sensitivity: a
    /// resonance peak can exceed 1 between two points of the grid.
    fn margins(&self, grid: &[f64]) -> Margins {
        let abs = |l: C64| l.0.hypot(l.1);
        let sensitivity = |l: C64| 1.0 / (1.0 + l.0).hypot(l.1);
        // Angle between L and −1 in °.
        let phase = |l: C64| (-l.1).atan2(-l.0).to_degrees().abs();
        let mut m = Margins {
            f_crossover: None,
            phase: None,
            gain: None,
            m_s: 0.0,
            near: Vec::new(),
        };
        let mut points: Vec<(f64, C64)> = grid.iter().map(|&f| (f, self.at(f))).collect();
        let mut extrema = Vec::new();
        for w in points.windows(3) {
            let (a, b) = (w[0].0, w[2].0);
            let local_max = |y: &dyn Fn(C64) -> f64| {
                let v = y(w[1].1);
                v > y(w[0].1) && v >= y(w[2].1)
            };
            if local_max(&sensitivity) {
                m.m_s = m.m_s.max(self.maximum(a, b, &sensitivity).1);
            }
            if abs(w[1].1) <= 1.0 {
                if local_max(&abs) {
                    let (f, top) = self.maximum(a, b, &abs);
                    extrema.push(f);
                    if (NEAR_CROSSOVER..=1.0).contains(&top) {
                        m.near.push((f, phase(self.at(f))));
                    }
                }
            } else if local_max(&|l| -abs(l)) {
                extrema.push(self.maximum(a, b, &|l| -abs(l)).0);
            }
        }
        if !extrema.is_empty() {
            points.extend(extrema.iter().map(|&f| (f, self.at(f))));
            points.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let root = |mut a: f64, mut b: f64, side: &dyn Fn(C64) -> bool| {
            let left = side(self.at(a));
            for _ in 0..40 {
                let c = 0.5 * (a + b);
                if side(self.at(c)) == left {
                    a = c;
                } else {
                    b = c;
                }
            }
            0.5 * (a + b)
        };
        for &(_, l) in &points {
            m.m_s = m.m_s.max(sensitivity(l));
        }
        for w in points.windows(2) {
            let ((f_0, l_0), (f, l)) = (w[0], w[1]);
            if (abs(l_0) > 1.0) != (abs(l) > 1.0) {
                let f_c = root(f_0, f, &|x| abs(x) > 1.0);
                let distance = phase(self.at(f_c));
                m.phase = Some(m.phase.map_or(distance, |p| p.min(distance)));
                m.f_crossover = Some(f_c);
            }
            if (l_0.1 > 0.0) != (l.1 > 0.0) && l_0.0.min(l.0) < 0.0 {
                let x = self.at(root(f_0, f, &|x| x.1 > 0.0));
                m.add_gain(x.0);
            }
        }
        // At half the sampling frequency the loop gain is real.
        if let Some((_, l)) = points.last() {
            m.add_gain(l.0);
        }
        m
    }

    /// Largest value of `y` of the loop gain between the frequencies `a` and `b` (Hz), with one
    /// maximum in between, and its frequency (ternary search).
    fn maximum(&self, mut a: f64, mut b: f64, y: &dyn Fn(C64) -> f64) -> (f64, f64) {
        for _ in 0..25 {
            let (c, d) = (a + (b - a) / 3.0, b - (b - a) / 3.0);
            if y(self.at(c)) < y(self.at(d)) {
                a = c;
            } else {
                b = d;
            }
        }
        let f = 0.5 * (a + b);
        (f, y(self.at(f)))
    }
}

impl Margins {
    /// Takes a crossing of the real axis at `re` into account.
    fn add_gain(&mut self, re: f64) {
        if re < 0.0 && re > -1.0 {
            let k = -1.0 / re;
            self.gain = Some(self.gain.map_or(k, |g| g.min(k)));
        }
    }
}

struct Recovery {
    /// Largest |deviation| in V.
    peak: f64,
    /// Time until it stays below 10 % of the peak in s.
    time: Option<f64>,
    /// Σ t·|deviation|·t_s in V·s².
    itae: f64,
}

impl Sampled {
    /// Frequencies from far below the crossover to half the sampling frequency in Hz, `n`
    /// logarithmically spaced ones and those of the resonance peak.
    fn grid(&self, g: &ControlGains, n: usize) -> Vec<f64> {
        let top = 0.5 / self.t_s;
        // The integral part alone crosses 1 at gain·ki/(2π).
        let low = (0.05 * self.gain * g.ki / (2.0 * PI)).min(0.01 * top);
        let ratio = (top / low).ln();
        let mut grid: Vec<f64> = (0..n)
            .map(|i| low * (ratio * i as f64 / n as f64).exp())
            .chain(self.peak.iter().copied().filter(|&f| f > low && f < top))
            .collect();
        grid.sort_by(f64::total_cmp);
        grid.push(top);
        grid
    }

    /// Output voltage deviation after a step of the load current and of the duty cycle by `step`
    /// (A, dimensionless), over `steps` samples; stops early when the time-weighted error is
    /// above `limit`.
    fn recovery(&self, g: &ControlGains, step: (f64, f64), steps: usize, limit: f64) -> Recovery {
        let kick = [0, 1].map(|i| self.load[i] * step.0 + (self.new[i] + self.old[i]) * step.1);
        let t = self.t_s;
        let alpha = t / (g.t_f + t);
        let (mut x, mut integral, mut slope, mut v_last) = ([0.0; 2], 0.0, 0.0, 0.0);
        // Duty cycles of the samples k, k − 1, …, k − a − 1.
        let mut duty = vec![0.0; self.a + 2];
        let mut trace = Vec::with_capacity(steps);
        let mut out = Recovery {
            peak: 0.0,
            time: None,
            itae: 0.0,
        };
        for k in 0..steps {
            // The step comes right after sample 0.
            let v = dot(self.c, x) + if k > 0 { self.r * step.0 } else { 0.0 };
            out.peak = out.peak.max(v.abs());
            out.itae += k as f64 * t * v.abs() * t;
            trace.push(v);
            if out.itae.is_nan() || out.itae >= limit {
                out.itae = f64::INFINITY;
                return out;
            }
            integral -= g.ki * t * v;
            slope += ((v - v_last) / t - slope) * alpha;
            v_last = v;
            duty.rotate_right(1);
            duty[0] = integral - g.kp * v - g.kd * slope;
            let (d_new, d_old) = (duty[self.a], duty[self.a + 1]);
            let free = mul_vec(&self.f, x);
            x = [0, 1].map(|i| free[i] + self.new[i] * d_new + self.old[i] * d_old + kick[i]);
        }
        let last = trace.iter().rposition(|v| v.abs() > 0.1 * out.peak);
        out.time = last.filter(|&k| k + 1 < steps).map(|k| (k + 1) as f64 * t);
        out
    }
}

/// `x` rounded to three significant digits.
fn round3(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    format!("{x:.2e}").parse().unwrap_or(x)
}

/// Pattern search over the logarithms of the gains: a coarse grid over the whole useful range,
/// then steps along all axes and diagonals around the best point, halved when none is better.
/// `points`: size of the frequency grid.
fn search(
    plants: &[Sampled],
    i_out: f64,
    law: ControlLaw,
    target: &DesignTarget,
    points: usize,
) -> Option<ControlGains> {
    let p = &plants[0];
    let gains = |x: &[f64; 3]| ControlGains {
        kp: round3(x[0].exp()),
        ki: round3(x[1].exp()),
        kd: match law {
            ControlLaw::Pi => 0.0,
            ControlLaw::Pid => round3(x[2].exp()),
        },
        t_f: match law {
            ControlLaw::Pi => 0.0,
            ControlLaw::Pid => target.t_f,
        },
    };
    let steps = plants.iter().map(|p| p.settle).max().unwrap_or(0);
    let cost = |x: &[f64; 3], best: f64| -> f64 {
        let g = gains(x);
        for p in plants {
            let open = OpenLoop::new(p, &g);
            if !open.stable() {
                return f64::INFINITY;
            }
            let m = open.margins(&p.grid(&g, points));
            if !target.kept(&m) {
                return f64::INFINITY;
            }
        }
        let mut sum = 0.0;
        for p in plants {
            for step in [(0.5 * i_out, 0.0), (0.0, 0.1 * p.d)] {
                sum += p.recovery(&g, step, steps, best - sum).itae;
            }
        }
        sum
    };
    // kp around 1/gain; the integral part alone crosses 1 at gain·ki; the derivative part alone
    // crosses 1 at gain·kd·ω_0² above the resonance.
    let fastest = 2.0 * PI * target.f_c_max.min(0.5 / p.t_s);
    let range = [
        (1e-3 / p.gain, 1e2 / p.gain),
        (1e-5 * fastest / p.gain, 10.0 * fastest / p.gain),
        (
            0.02 / (p.gain * p.omega_0),
            10.0 * fastest / (p.gain * p.omega_0 * p.omega_0),
        ),
    ]
    .map(|(a, b): (f64, f64)| (a.ln(), b.max(10.0 * a).ln()));
    let count = match law {
        ControlLaw::Pi => [21, 25, 1],
        ControlLaw::Pid => [16, 19, 13],
    };
    let at = |j: usize, i: usize| {
        let (a, b) = range[j];
        a + (b - a) * i as f64 / (count[j].max(2) - 1) as f64
    };
    let mut best = (f64::INFINITY, [0.0; 3]);
    for i in 0..count[0] {
        for j in 0..count[1] {
            for k in 0..count[2] {
                let x = [at(0, i), at(1, j), at(2, k)];
                let c = cost(&x, best.0);
                if c < best.0 {
                    best = (c, x);
                }
            }
        }
    }
    if !best.0.is_finite() {
        return None;
    }
    let mut width: [f64; 3] =
        std::array::from_fn(|j| 0.5 * (range[j].1 - range[j].0) / (count[j].max(2) - 1) as f64);
    let last_axis: &[f64] = match law {
        ControlLaw::Pi => &[0.0],
        ControlLaw::Pid => &[-1.0, 0.0, 1.0],
    };
    // 0.5 % is finer than the last digit of the rounded gains matters.
    while width.iter().any(|w| *w > 0.005) {
        let (center, before) = (best.1, best.0);
        for a in [-1.0, 0.0, 1.0] {
            for b in [-1.0, 0.0, 1.0] {
                for &c in last_axis {
                    let x = [
                        center[0] + a * width[0],
                        center[1] + b * width[1],
                        center[2] + c * width[2],
                    ];
                    let value = cost(&x, best.0);
                    if value < best.0 {
                        best = (value, x);
                    }
                }
            }
        }
        // Less than 0.1 % better counts as no progress, so that the search ends.
        if best.0 > before * 0.999 {
            width = width.map(|w| 0.5 * w);
        }
    }
    Some(gains(&best.1))
}
