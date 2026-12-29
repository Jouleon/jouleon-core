//! Exact periodic steady state of the resonant converters ([`super::cllc`],
//! [`super::bidirectional_cll`]) with the on-resistance of the switches, simulation mode 1.
//!
//! The first-harmonic approximation ([`super::resonant`]) replaces the square waves by their
//! fundamentals and leaves out the resistances. Its currents are off by tens of per cent below the
//! series resonance and by a factor above it, and near the resonance, where only the resistances
//! limit the current, it has no limit at all. This module solves the same circuit without these two
//! approximations. It is the circuit of the mode-3 templates
//! ([`crate::circuit::templates::CllcTemplate`]) without their numerical snubber.
//!
//! # Circuit
//!
//! All quantities referred to the primary. Index d: driving side, r: receiving side (forward: d =
//! primary, r = secondary; reverse: swapped); s = ±1 the driving bridge (+1 in the first half
//! period), ρ the state of the receiving bridge: ±1 conducting with the sign of i_r, 0 blocking.
//!
//! ```text
//! s·V_d = R_d·i_d + L_d·di_d/dt + v_d + L_m·d(i_d − i_r)/dt        C_d·dv_d/dt = i_d
//! L_m·d(i_d − i_r)/dt = L_r·di_r/dt + v_r + R_r·i_r + ρ·V_r        C_r·dv_r/dt = i_r
//! ρ = 0:  i_r = 0,  (L_d + L_m)·di_d/dt = s·V_d − R_d·i_d − v_d
//! ```
//!
//! The rectifier starts to conduct when its open-circuit voltage v_b = L_m·di_d/dt − v_r reaches
//! ±V_r and stops when i_r returns to zero (synchronous rectification with ideal timing). A side
//! without a series capacitor (CLL secondary) has v = 0. Every bridge has two switches in the
//! current path: R = 2·R_DS(on), the secondary one times n².
//!
//! # Solution
//!
//! Between two events the circuit is linear with constant sources, so the state follows from a matrix
//! exponential (scaling and squaring; Moler & Van Loan, SIAM Rev. 45 (2003) 3–49). The events are
//! located on that solution. The two half periods mirror each other, x(T/2) = −x(0), which Newton's
//! method solves for x(0) (shooting; Aprille & Trick, Proc. IEEE 60 (1972) 108–114). The derivative of
//! x(T/2) is the product of the matrix exponentials and, at every event with the guard g, of
//! I + (f⁺ − f⁻)·∇gᵀ/(∇g·f⁻) (Leine & Nijmeijer, Dynamics and Bifurcations of Non-Smooth Mechanical
//! Systems, 2004, ch. 7). The averages use Simpson's rule on steps of at most 0.1 rad.
//!
//! # Limits
//!
//! - The four switches of a bridge enter the tank with the mean of their R_DS(on), so the half periods
//!   stay mirrored; every switch has its own R_DS(on) in its loss.
//! - Dead time does not act on the tank; the body diodes do not conduct ([`super::resonant`]).
//! - No winding or core resistance.

use serde::{Deserialize, Serialize};

use super::resonant::{
    check_len, check_switches, PowerDirection, ResonantSwitch, Switched, Tank, ZvsResult,
    ZvsTransition, RESONANT_SWITCHES,
};
use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::MosfetParams;
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures, ThermalNetwork};
use crate::{Error, Result};

/// Exact operating point of a resonant converter (module docs), the counterpart of
/// [`super::ResonantFha`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResonantSteadyState {
    /// Power flow direction.
    pub direction: PowerDirection,
    /// Voltage gain M (dimensionless, > 0): n·V_2/V_1 forward, V_1/(n·V_2) reverse.
    pub gain: f64,
    /// Power into V_2 in W, signed: > 0 forward, < 0 reverse (V_2 delivers it).
    pub p_out: f64,
    /// Power that the receiving source absorbs in W (> 0): at V_2 forward, at V_1 reverse.
    pub p_received: f64,
    /// DC current at port 1 in A: > 0 forward (drawn from V_1), < 0 reverse (delivered to V_1).
    pub i_in: f64,
    /// DC current into V_2 in A, `p_out/V_2`.
    pub i_out: f64,
    /// RMS of the primary winding (tank) current in A.
    pub i_1_rms: f64,
    /// RMS of the secondary winding current in A, on the secondary side.
    pub i_2_rms: f64,
    /// RMS of the magnetizing current referred to the primary in A.
    pub i_m_rms: f64,
    /// Part of the period in which the receiving bridge conducts (dimensionless, 0…1).
    pub conduction: f64,
    /// `true` if the driving bridge turns on with a negative current (its body diode or channel
    /// carries it), the precondition of zero-voltage switching.
    pub zvs: bool,
    /// Current of the driving bridge at the turn-on of its leg a (c) upper switch in A, in
    /// driving-side units (negative: ZVS).
    pub i_switched: f64,
    /// Current at the turn-off of that switch in A, `−i_switched` (> 0: hard turn-off).
    pub i_turn_off: f64,
}

/// Mode-1 result of a resonant converter from its exact steady state (module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantExactLosses {
    /// Operating point at the on-resistances of these junction temperatures.
    pub state: ResonantSteadyState,
    /// The [`RESONANT_SWITCHES`] switches in position order.
    pub switches: Vec<ResonantSwitch>,
    /// ZVS transition of the driving bridge in the dead time with the charge of the exact current;
    /// `None` without dead time or output capacitance (`t_dead` = 0 or `c_oss` = 0).
    /// [`ZvsResult::margin_within_fha_error`] is always `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zvs: Option<ZvsResult>,
}

impl ResonantExactLosses {
    /// Sum of all switch losses in W.
    pub fn total(&self) -> f64 {
        self.switches.iter().map(|s| s.losses.total()).sum()
    }

    /// Total loss per switch in W, in position order.
    pub fn switch_totals(&self) -> Vec<f64> {
        self.switches.iter().map(|s| s.losses.total()).collect()
    }
}

/// Result of a resonant converter's `exact_losses_coupled`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantExactThermalResult {
    /// Losses at the final junction temperatures.
    pub losses: ResonantExactLosses,
    /// Junction temperature per switch in °C.
    pub t_j: Vec<f64>,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// Result of a resonant converter's `exact_losses_coupled_shared_heatsink`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResonantExactSharedHeatsinkResult {
    /// Losses at the final junction temperatures.
    pub losses: ResonantExactLosses,
    /// Junction, case and heat-sink temperatures in °C (device k = switch position k).
    pub temperatures: SharedHeatsinkTemperatures,
    /// Fixed-point iterations.
    pub iterations: usize,
}

/// Size of the extended state [i_d, i_r, v_d, v_r, q, 1]: currents, capacitor voltages, charge
/// ∫i_d dt and the constant that carries the sources. In the units of [`Circuit`].
const N: usize = 6;
/// The states of the shooting: i_d, i_r, v_d, v_r.
const S: usize = 4;
type M = [[f64; N]; N];
type X = [f64; N];

/// Largest phase ‖A‖·h of one step (rad).
const MAX_PHASE: f64 = 0.1;
/// Most steps per half period: f_sw about 1/5000 of the fastest tank frequency.
const MAX_STEPS: usize = 200_000;
/// Newton iterations of the shooting per start value.
const MAX_NEWTON: usize = 60;
/// Residual |x(T/2) + x(0)| of the shooting, relative to the largest state.
const TOL: f64 = 1e-11;

fn mul(a: &M, b: &M) -> M {
    let mut c = [[0.0; N]; N];
    for i in 0..N {
        for k in 0..N {
            let f = a[i][k];
            if f != 0.0 {
                for j in 0..N {
                    c[i][j] += f * b[k][j];
                }
            }
        }
    }
    c
}

fn apply(a: &M, x: &X) -> X {
    std::array::from_fn(|i| (0..N).map(|j| a[i][j] * x[j]).sum())
}

fn norm(a: &M) -> f64 {
    let row = |r: &[f64; N]| r.iter().map(|v| v.abs()).sum::<f64>();
    a.iter().map(row).fold(0.0, f64::max)
}

const IDENTITY: M = {
    let mut m = [[0.0; N]; N];
    let mut i = 0;
    while i < N {
        m[i][i] = 1.0;
        i += 1;
    }
    m
};

/// e^{A·t}: Taylor series of A·t/2^k with ‖A·t/2^k‖ ≤ 1/2, then k squarings.
fn expm(a: &M, t: f64) -> M {
    let k = (2.0 * norm(a) * t.abs()).log2().ceil().max(0.0) as i32;
    let h = t / 2f64.powi(k);
    let b: M = std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] * h));
    let mut sum = IDENTITY;
    let mut term = IDENTITY;
    for n in 1..=16 {
        term = mul(&term, &b);
        for i in 0..N {
            for j in 0..N {
                term[i][j] /= n as f64;
                sum[i][j] += term[i][j];
            }
        }
        if norm(&term) < 1e-17 {
            break;
        }
    }
    for _ in 0..k {
        sum = mul(&sum, &sum);
    }
    sum
}

/// The circuit of the first half period (s = +1) in the units V_d (voltage), V_d/Z_0 (current) and
/// T/2 (time), Z_0 = √(L_1/C_1).
struct Circuit {
    /// Receiving voltage V_r/V_d.
    v_r: f64,
    /// Matrices of the modes ρ = −1, 0, +1.
    a: [M; 3],
    /// L_m·di_d/dt − v_r of the blocking bridge as a row on the state.
    v_b: X,
    /// Steps per half period and e^{A·h/2} per mode.
    steps: usize,
    half: [M; 3],
}

/// Averages over the half period, in the units of [`Circuit`].
#[derive(Default)]
struct Averages {
    i_d: f64,
    i_r: f64,
    i_d2: f64,
    i_r2: f64,
    i_m2: f64,
    conduction: f64,
}

/// One pass of the half period from a start state.
struct Pass {
    end: X,
    /// ∂x(T/2)/∂x(0).
    derivative: M,
}

fn index(rho: i8) -> usize {
    (rho + 1) as usize
}

impl Circuit {
    fn new(t: &Tank, r_d: f64, r_r: f64) -> Result<Self> {
        let n2 = t.n * t.n;
        // (L, 1/C) of both sides, referred.
        let one = (t.l_1, 1.0 / t.c_1);
        let two = t.tank_2.map_or((0.0, 0.0), |(l, c)| (n2 * l, n2 / c));
        let reverse = t.direction == PowerDirection::Reverse;
        let ((l_d, e_d), (l_r, e_r)) = if reverse { (two, one) } else { (one, two) };
        let (v_d, v_r) = t.referred_voltages();
        let z0 = (t.l_1 / t.c_1).sqrt();
        let time = 0.5 / t.f_sw;
        // Units: L → L/(Z_0·T/2), 1/C → (T/2)/(C·Z_0), R → R/Z_0.
        let l = |x: f64| x / (z0 * time);
        let (l_d, l_r, l_m) = (l(l_d), l(l_r), l(t.l_m));
        let (e_d, e_r) = (e_d * time / z0, e_r * time / z0);
        let (r_d, r_r) = (r_d / z0, r_r / z0);
        let v_r = v_r / v_d;
        // The two meshes solved for the derivatives, with u_d and u_r the voltages that remain for the
        // inductances: (L_d + L_m)·i_d' − L_m·i_r' = u_d, −L_m·i_d' + (L_m + L_r)·i_r' = u_r.
        let det = l_d * l_m + l_d * l_r + l_m * l_r;
        let conducting = |rho: f64| {
            let u_d: X = [-r_d, 0.0, -1.0, 0.0, 0.0, 1.0];
            let u_r: X = [0.0, -r_r, 0.0, -1.0, 0.0, -rho * v_r];
            let mut a = [[0.0; N]; N];
            for j in 0..N {
                a[0][j] = ((l_m + l_r) * u_d[j] + l_m * u_r[j]) / det;
                a[1][j] = (l_m * u_d[j] + (l_d + l_m) * u_r[j]) / det;
            }
            a[2][0] = e_d;
            a[3][1] = e_r;
            a[4][0] = 1.0;
            a
        };
        let mut blocking = [[0.0; N]; N];
        let s = 1.0 / (l_d + l_m);
        blocking[0] = [-r_d * s, 0.0, -s, 0.0, 0.0, s];
        blocking[2][0] = e_d;
        blocking[4][0] = 1.0;
        let mut v_b: X = std::array::from_fn(|j| l_m * blocking[0][j]);
        v_b[3] -= 1.0;
        let a = [conducting(-1.0), blocking, conducting(1.0)];
        // Steps for the accuracy of the averages; only the rate of the states (without the column of
        // the source voltages, large at an extreme gain) decides whether the half period is too long.
        let states = |m: &M| {
            let mut m = *m;
            m.iter_mut().for_each(|row| row[N - 1] = 0.0);
            norm(&m)
        };
        let rate = a.iter().map(states).fold(0.0, f64::max);
        let full = a.iter().map(norm).fold(0.0, f64::max);
        let steps = (full / MAX_PHASE).ceil().clamp(16.0, MAX_STEPS as f64);
        if !(full.is_finite() && rate <= MAX_PHASE * MAX_STEPS as f64) {
            return Err(Error::InvalidParameter(format!(
                "{}: f_sw = {} Hz is too far below the resonances of the tank for the exact steady \
                 state",
                t.name, t.f_sw
            )));
        }
        let h = 0.5 / steps;
        Ok(Self {
            v_r,
            half: std::array::from_fn(|k| expm(&a[k], h)),
            a,
            v_b,
            steps: steps as usize,
        })
    }

    fn open_voltage(&self, x: &X) -> f64 {
        (0..N).map(|j| self.v_b[j] * x[j]).sum()
    }

    /// State of the receiving bridge that fits the state `x`.
    fn mode(&self, x: &X) -> i8 {
        if x[1] != 0.0 {
            return if x[1] > 0.0 { 1 } else { -1 };
        }
        let v = self.open_voltage(x);
        if v.abs() < self.v_r {
            0
        } else if v > 0.0 {
            1
        } else {
            -1
        }
    }

    /// Guard of the mode `rho` (≥ 0 while it lasts) and its gradient.
    fn guard(&self, rho: i8, x: &X) -> (f64, X) {
        if rho != 0 {
            let mut g = [0.0; N];
            g[1] = f64::from(rho);
            return (f64::from(rho) * x[1], g);
        }
        let v = self.open_voltage(x);
        (self.v_r - v.abs(), self.v_b.map(|y| -v.signum() * y))
    }

    /// Time in (0, `h`] at which the guard of the mode `rho` reaches zero from the state `x`, whose
    /// guard is < 0 after `h`: bisection down to the resolution of the time.
    fn event(&self, rho: i8, x: &X, h: f64) -> f64 {
        let at = |t: f64| self.guard(rho, &apply(&expm(&self.a[index(rho)], t), x));
        let (mut lo, mut hi) = (0.0, h);
        let mut t = 0.5 * h;
        for _ in 0..80 {
            let y = apply(&expm(&self.a[index(rho)], t), x);
            let (g, grad) = at(t);
            if g > 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            if hi - lo <= 1e-15 {
                break;
            }
            // Newton step on g(t), bisection where it leaves the bracket.
            let f = apply(&self.a[index(rho)], &y);
            let slope: f64 = (0..N).map(|j| grad[j] * f[j]).sum();
            let next = t - g / slope;
            let inside = next > lo && next < hi;
            if inside && (next - t).abs() <= 1e-15 {
                return next;
            }
            t = if inside { next } else { 0.5 * (lo + hi) };
        }
        hi
    }

    /// Runs the half period from `x`; `visit(ρ, h, start, middle, end)` sees every step.
    fn run(&self, start: &X, mut visit: impl FnMut(i8, f64, &X, &X, &X)) -> Result<Pass> {
        let mut x = *start;
        let mut rho = self.mode(&x);
        if rho == 0 {
            x[1] = 0.0;
        }
        let mut d = IDENTITY;
        let h = 1.0 / self.steps as f64;
        let mut events = 0;
        for _ in 0..self.steps {
            let mut left = h;
            while left > 0.0 {
                let k = index(rho);
                let whole = left == h;
                let phi = if whole {
                    self.half[k]
                } else {
                    expm(&self.a[k], 0.5 * left)
                };
                let mid = apply(&phi, &x);
                let end = apply(&phi, &mid);
                if self.guard(rho, &end).0 >= 0.0 {
                    visit(rho, left, &x, &mid, &end);
                    d = mul(&phi, &mul(&phi, &d));
                    x = end;
                    break;
                }
                events += 1;
                if events > 1000 {
                    return Err(Error::NoConvergence { iterations: events });
                }
                let t = self.event(rho, &x, left);
                let phi = expm(&self.a[k], 0.5 * t);
                let mid = apply(&phi, &x);
                let mut y = apply(&phi, &mid);
                let (_, grad) = self.guard(rho, &y);
                let before = apply(&self.a[k], &y);
                if rho != 0 {
                    y[1] = 0.0;
                }
                // A conducting bridge ends in the blocking one or, where the voltage is high enough, in
                // the opposite direction. A blocking bridge conducts in the direction of its voltage.
                let next = if rho != 0 {
                    self.mode(&y)
                } else if self.open_voltage(&y) > 0.0 {
                    1
                } else {
                    -1
                };
                visit(rho, t, &x, &mid, &y);
                d = mul(&phi, &mul(&phi, &d));
                let after = apply(&self.a[index(next)], &y);
                let slope: f64 = (0..N).map(|j| grad[j] * before[j]).sum();
                if slope != 0.0 {
                    let mut jump = IDENTITY;
                    for i in 0..N {
                        for j in 0..N {
                            jump[i][j] += (after[i] - before[i]) * grad[j] / slope;
                        }
                    }
                    d = mul(&jump, &d);
                }
                x = y;
                left -= t;
                rho = next;
            }
        }
        Ok(Pass {
            end: x,
            derivative: d,
        })
    }

    /// Residual x(T/2) + x(0) of a pass from `x`, and its largest value relative to the states.
    fn residual(x: &X, end: &X) -> ([f64; S], f64) {
        let r: [f64; S] = std::array::from_fn(|k| end[k] + x[k]);
        let size = (0..S)
            .map(|k| x[k].abs().max(end[k].abs()))
            .fold(1e-9, f64::max);
        (r, r.iter().fold(0.0, |m: f64, v| m.max(v.abs())) / size)
    }

    /// Newton's method for x(T/2) = −x(0) from `x`; `None` if it does not converge.
    fn shoot(&self, mut x: X) -> Result<Option<X>> {
        let mut pass = self.run(&x, |_, _, _, _, _| {})?;
        let (mut r, mut size) = Self::residual(&x, &pass.end);
        for _ in 0..MAX_NEWTON {
            if size <= TOL {
                return Ok(Some(x));
            }
            let mut a = [[0.0; S + 1]; S];
            for i in 0..S {
                for j in 0..S {
                    a[i][j] = pass.derivative[i][j] + f64::from(u8::from(i == j));
                }
                a[i][S] = -r[i];
            }
            let Some(dx) = solve(a) else {
                return Ok(None);
            };
            // Shorten the step until the residual falls.
            let mut factor = 1.0;
            let accepted = loop {
                let mut y = x;
                for k in 0..S {
                    y[k] += factor * dx[k];
                }
                y[4] = 0.0;
                let p = self.run(&y, |_, _, _, _, _| {})?;
                let (r_y, s_y) = Self::residual(&y, &p.end);
                if s_y < size {
                    break Some((y, p, r_y, s_y));
                }
                factor *= 0.5;
                if factor < 1e-3 {
                    break None;
                }
            };
            match accepted {
                Some((y, p, r_y, s_y)) => (x, pass, r, size) = (y, p, r_y, s_y),
                // The rounding floor is close enough.
                None => return Ok((size <= 1e3 * TOL).then_some(x)),
            }
        }
        Ok(None)
    }

    /// Start state x(0) of the periodic steady state, from the guess `x` or else from a start-up.
    fn steady_state(&self, guess: Option<X>) -> Result<X> {
        if let Some(x) = guess {
            if let Some(x) = self.shoot(x)? {
                return Ok(x);
            }
        }
        // Start-up from rest: x ← −x(T/2) is the next half period in mirrored coordinates.
        let mut x: X = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let mut half_periods = 0;
        for more in [20, 60, 200, 600, 2000] {
            for _ in 0..more {
                let end = self.run(&x, |_, _, _, _, _| {})?.end;
                x = [-end[0], -end[1], -end[2], -end[3], 0.0, 1.0];
            }
            half_periods += more;
            if let Some(x) = self.shoot(x)? {
                return Ok(x);
            }
        }
        Err(Error::NoConvergence {
            iterations: half_periods,
        })
    }

    fn averages(&self, x: &X) -> Result<Averages> {
        let mut a = Averages::default();
        self.run(x, |rho, h, p, q, r| {
            let f = |g: &dyn Fn(&X) -> f64| h / 6.0 * (g(p) + 4.0 * g(q) + g(r));
            a.i_d += f(&|x| x[0]);
            a.i_d2 += f(&|x| x[0] * x[0]);
            a.i_m2 += f(&|x| (x[0] - x[1]).powi(2));
            if rho != 0 {
                a.i_r += f64::from(rho) * f(&|x| x[1]);
                a.i_r2 += f(&|x| x[1] * x[1]);
                a.conduction += h;
            }
        })?;
        Ok(a)
    }

    /// Charge −∫i_d dt after the switching instant over the time `t_d`: (largest value up to there,
    /// value at `t_d`, first time at which it reaches `q_req`), time and charge in the units of the
    /// circuit. The current is negative at a zero-voltage turn-on.
    fn charge(&self, x: &X, t_d: f64, q_req: f64) -> Result<(f64, f64, Option<f64>)> {
        let mut points = vec![(0.0, 0.0, -x[0])];
        let mut t = 0.0;
        self.run(x, |_, h, _, q, r| {
            points.push((t + 0.5 * h, -q[4], -q[0]));
            points.push((t + h, -r[4], -r[0]));
            t += h;
        })?;
        // Cubic between two points from the charges and the currents at both.
        let (mut peak, mut last, mut reached) = (0.0f64, 0.0, None);
        for w in points.windows(2) {
            let ((t0, q0, i0), (t1, q1, i1)) = (w[0], w[1]);
            let h = t1 - t0;
            if t0 >= t_d || h <= 0.0 {
                continue;
            }
            let at = |s: f64| {
                let (a, b) = (s * s * (3.0 - 2.0 * s), s * (1.0 - s));
                q0 + (q1 - q0) * a + h * b * (i0 * (1.0 - s) - i1 * s)
            };
            let s_end = ((t_d - t0) / h).min(1.0);
            last = at(s_end);
            let mut top = (s_end, last);
            // The current changes its sign: largest charge at the zero of the linear current.
            if i0 > 0.0 && i1 < 0.0 && i0 / (i0 - i1) < s_end {
                let s = i0 / (i0 - i1);
                top = (s, at(s));
            }
            if reached.is_none() && top.1 >= q_req {
                let (mut lo, mut hi) = (0.0, top.0);
                for _ in 0..60 {
                    let s = 0.5 * (lo + hi);
                    if at(s) < q_req {
                        lo = s;
                    } else {
                        hi = s;
                    }
                }
                reached = Some(t0 + hi * h);
            }
            peak = peak.max(top.1);
        }
        Ok((peak, last, reached))
    }
}

/// Solution of the 4×4 system in the augmented matrix `a` (partial pivoting); `None` if singular.
fn solve(mut a: [[f64; S + 1]; S]) -> Option<[f64; S]> {
    for c in 0..S {
        let p = (c..S).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c] == 0.0 || !a[p][c].is_finite() {
            return None;
        }
        a.swap(c, p);
        for i in c + 1..S {
            let f = a[i][c] / a[c][c];
            for j in c..=S {
                a[i][j] -= f * a[c][j];
            }
        }
    }
    let mut x = [0.0; S];
    for i in (0..S).rev() {
        let s: f64 = (i + 1..S).map(|j| a[i][j] * x[j]).sum();
        x[i] = (a[i][S] - s) / a[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

impl Tank {
    /// Source voltages of the driving and the receiving side, referred to the primary, in V.
    fn referred_voltages(&self) -> (f64, f64) {
        let v_2 = self.n * self.v_2;
        match self.direction {
            PowerDirection::Forward => (self.v_1, v_2),
            PowerDirection::Reverse => (v_2, self.v_1),
        }
    }

    /// Exact steady state (module docs) with the path resistances of the bridges `r_1` (primary) and
    /// `r_2` (secondary side, not referred) in Ω, and the ZVS transition of the driving bridge.
    pub(crate) fn exact(
        &self,
        r_1: f64,
        r_2: f64,
    ) -> Result<(ResonantSteadyState, Option<ZvsResult>)> {
        for (name, r) in [("primary", r_1), ("secondary", r_2)] {
            if !(r.is_finite() && r >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "{}: resistance of the {name} bridge {r} Ω must be finite and >= 0",
                    self.name
                )));
            }
        }
        self.check_reverse_step_up()?;
        let reverse = self.direction == PowerDirection::Reverse;
        let r_2 = self.n * self.n * r_2;
        let (r_d, r_r) = if reverse { (r_2, r_1) } else { (r_1, r_2) };
        let c = Circuit::new(self, r_d, r_r)?;
        let (v_d, v_r) = self.referred_voltages();
        let z0 = (self.l_1 / self.c_1).sqrt();
        let (i_unit, t_unit) = (v_d / z0, 0.5 / self.f_sw);
        let guess = self
            .driving_start()
            .map(|[i_d, i_r, u_d, u_r]| {
                [i_d / i_unit, i_r / i_unit, u_d / v_d, u_r / v_d, 0.0, 1.0]
            })
            .filter(|x| x.iter().all(|v| v.is_finite() && v.abs() < 1e3));
        let x = c.steady_state(guess)?;
        let a = c.averages(&x)?;
        if a.i_r <= 0.0 {
            return Err(self.no_power());
        }
        let to_drive = if reverse { self.n } else { 1.0 };
        let i_switched = to_drive * i_unit * x[0];
        let zvs = match &self.zvs {
            Some(z) => Some(self.exact_transition(&c, &x, z, i_unit * t_unit * to_drive)?),
            None => None,
        };
        let (p_drive, p_received) = (v_d * i_unit * a.i_d, v_r * i_unit * a.i_r);
        let (i_d, i_r) = (i_unit * a.i_d2.sqrt(), i_unit * a.i_r2.sqrt());
        let (i_1, i_2, p_1, p_2) = if reverse {
            (i_r, self.n * i_d, -p_received, -p_drive)
        } else {
            (i_d, self.n * i_r, p_drive, p_received)
        };
        let s = ResonantSteadyState {
            direction: self.direction,
            gain: v_r / v_d,
            p_out: p_2,
            p_received,
            i_in: p_1 / self.v_1,
            i_out: p_2 / self.v_2,
            i_1_rms: i_1,
            i_2_rms: i_2,
            i_m_rms: i_unit * a.i_m2.sqrt(),
            conduction: a.conduction.min(1.0),
            zvs: i_switched < 0.0,
            i_switched,
            i_turn_off: -i_switched,
        };
        let all = [
            s.gain,
            s.p_out,
            s.p_received,
            s.i_in,
            s.i_out,
            s.i_1_rms,
            s.i_2_rms,
            s.i_m_rms,
            s.i_switched,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok((s, zvs))
        } else {
            Err(Error::NonFinite(format!("{}: {s:?}", self.name)))
        }
    }

    /// ZVS transition with the charge of the exact current, `unit` in C per charge unit of `c`
    /// (driving-side units). The model is that of [`super::resonant::zvs_transition`]: the tank current
    /// does not notice the swing.
    fn exact_transition(
        &self,
        c: &Circuit,
        x: &X,
        z: &ZvsTransition,
        unit: f64,
    ) -> Result<ZvsResult> {
        let v = match self.direction {
            PowerDirection::Forward => self.v_1,
            PowerDirection::Reverse => self.v_2,
        };
        let q_required = 2.0 * z.c_oss * v;
        let t_unit = 0.5 / self.f_sw;
        let (q_available, v_residual, t) = if x[0] < 0.0 {
            let (peak, last, t) = c.charge(x, z.t_dead / t_unit, q_required / unit)?;
            let (peak, last) = (peak * unit, last * unit);
            // Swing up to the peak, back with the charge that flows after it.
            let swing = (peak / (2.0 * z.c_oss)).min(v);
            let back = (peak - last).max(0.0) / (2.0 * z.c_oss);
            (peak, v - (swing - back).max(0.0), t.map(|t| t * t_unit))
        } else {
            (0.0, v, None)
        };
        let r = ZvsResult {
            q_required,
            q_available,
            zvs_margin: q_available / q_required,
            t_transition: t,
            v_residual,
            e_on: z.c_oss * v_residual * v_residual,
            margin_within_fha_error: false,
        };
        if [r.q_available, r.zvs_margin, r.v_residual, r.e_on]
            .iter()
            .all(|x| x.is_finite())
        {
            Ok(r)
        } else {
            Err(Error::NonFinite(format!(
                "{} ZVS transition: {r:?}",
                self.name
            )))
        }
    }

    /// Mode-1 losses from the exact steady state at junction temperatures `t_j` (°C, one per switch).
    pub(crate) fn exact_losses(
        &self,
        switches: &[MosfetParams],
        t_j: &[f64],
    ) -> Result<ResonantExactLosses> {
        check_switches(self.name, switches, t_j)?;
        let path = |k: usize| -> Result<f64> {
            let r = (k..k + 4).map(|j| switches[j].r_ds_on_checked(t_j[j]));
            Ok(0.5 * r.sum::<Result<f64>>()?)
        };
        let (state, zvs) = self.exact(path(0)?, path(4)?)?;
        let switched = Switched {
            i_1_rms: state.i_1_rms,
            i_2_rms: state.i_2_rms,
            i_on: state.i_switched,
            i_off: state.i_turn_off,
            // Only after a zero-voltage turn-on, else the hard turn-on counts.
            e_oss: zvs.filter(|_| state.zvs).map_or(0.0, |z| z.e_on),
        };
        Ok(ResonantExactLosses {
            state,
            switches: self.switch_losses(switches, t_j, &switched)?,
            zvs,
        })
    }

    /// Exact losses with each switch on its own thermal path `r_th_ja` (K/W) to `t_ambient` (°C).
    pub(crate) fn exact_losses_coupled(
        &self,
        switches: &[MosfetParams],
        r_th_ja: &[f64],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantExactThermalResult> {
        check_len(self.name, "r_th_ja", r_th_ja.len())?;
        check_switches(self.name, switches, &[t_ambient; RESONANT_SWITCHES])?;
        let mut net = ThermalNetwork::new(RESONANT_SWITCHES);
        for (k, &r) in r_th_ja.iter().enumerate() {
            net.add_resistance(Some(k), None, r)?;
        }
        let nodes: Vec<usize> = (0..RESONANT_SWITCHES).collect();
        let res = solve_network_coupled(
            &net,
            &nodes,
            |t| Ok(self.exact_losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(ResonantExactThermalResult {
            losses: self.exact_losses(switches, &res.t_j)?,
            t_j: res.t_j,
            iterations: res.iterations,
        })
    }

    /// Exact losses with all switches on one shared heat sink (device k = switch position k).
    pub(crate) fn exact_losses_coupled_shared_heatsink(
        &self,
        switches: &[MosfetParams],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantExactSharedHeatsinkResult> {
        check_switches(self.name, switches, &[t_ambient; RESONANT_SWITCHES])?;
        self.check_heatsink(heatsink)?;
        let (temperatures, res) = heatsink.solve_coupled(
            |t| Ok(self.exact_losses(switches, t)?.switch_totals()),
            t_ambient,
            options,
        )?;
        Ok(ResonantExactSharedHeatsinkResult {
            losses: self.exact_losses(switches, &res.t_j)?,
            temperatures,
            iterations: res.iterations,
        })
    }
}
