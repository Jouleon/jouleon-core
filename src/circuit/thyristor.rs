//! Thyristors with firing control (jouleon/jouleon#426): the gate pulses of a line-commutated converter and the check
//! of the turn-off time.
//!
//! The element is [`super::ElementKind::Thyristor`]; the solver turns it on at a gate pulse with forward
//! voltage and off at the end of its current. The firing angle α counts from the *natural commutation
//! point*, the instant from which a diode in place of the thyristor would conduct:
//!
//! - single-phase bridge at v = V̂·sin(ω·t): the zero crossings, 0 and π;
//! - three-phase bridge at the phase voltages V̂·sin(ω·t), V̂·sin(ω·t − 2π/3), V̂·sin(ω·t + 2π/3): π/6 for the
//!   upper thyristor of the first phase, and every π/3 the next one in the order 1 to 6.
//!
//! With a continuous, smooth current the mean output voltages are
//!
//! - single-phase bridge V_d = (2·V̂/π)·cos α, less (2/π)·ω·L_s·I_d for the line inductance L_s;
//! - three-phase bridge V_d = (3·V̂_LL/π)·cos α, less (3/π)·ω·L_s·I_d.
//!
//! Source: N. Mohan, T. Undeland, W. Robbins, *Power Electronics*, 3rd ed., Wiley 2003, chapter 6.
//!
//! A bridge needs two thyristors conducting at once, also for the first pulse and with a current that
//! has gaps: use pulses longer than π/3 in the three-phase bridge.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use super::{Circuit, ElementKind, Pwm, SwitchingResult};
use crate::{Error, Result};

impl Pwm {
    /// Firing pulse of a thyristor in a line-commutated converter: once per period of the line voltage
    /// sin(2π·`f_line`·t) (Hz) from the angle `natural` + `alpha` for the angle `width`, all in rad
    /// (`natural`: natural commutation point, see [`super::thyristor`]; `alpha`: firing angle, finite;
    /// `width` in (0, 2π)). [`Pwm::validate`] reports values out of range.
    ///
    /// A control loop sets the angle in operation with a [`DriveKind::Phase`](super::DriveKind::Phase). Its value is
    /// added to the angle given here: Δα/2π, or α/2π with `alpha` = 0.
    pub fn firing(f_line: f64, natural: f64, alpha: f64, width: f64) -> Self {
        let phase = ((natural + alpha) / TAU).rem_euclid(1.0);
        Self {
            // The remainder of a tiny negative angle rounds to 1.
            phase: if phase >= 1.0 { 0.0 } else { phase },
            ..Self::new(f_line, width / TAU)
        }
    }
}

/// End of the current of a thyristor and the time that it had to recover its blocking capability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnOff {
    /// Index of the element in [`Circuit::elements`].
    pub element: usize,
    /// End of the current in s.
    pub t: f64,
    /// Hold-off time in s: from the end of the current until the voltage anode to cathode becomes
    /// positive again. `None` if that is not within the waveforms, or if the thyristor still has its gate
    /// pulse and conducts again before t_q is over, which a real one does as well.
    ///
    /// The voltage starts at the on-state voltage of the last instant, about V_T0, for example with an
    /// RC snubber or a resistive load. That remainder does not count if it falls to zero without rising above
    /// V_T0, with which the thyristor cannot conduct; the first microsecond, in which the snubber takes the
    /// last of the current, does not count either.
    pub hold_off: Option<f64>,
    /// Turn-off time t_q of the thyristor in s, 0 if it is not known.
    pub t_q: f64,
    /// The hold-off time is shorter than t_q: a real thyristor would conduct again (commutation
    /// failure), the simulated one blocks.
    pub violated: bool,
}

/// Every turn-off of a thyristor in the waveforms `res` of `c` with its hold-off time, in time order.
/// With `periodic` the waveforms are one period of a steady state, and a hold-off time goes on at their
/// start.
///
/// Errors: [`Error::InvalidParameter`] if `res` does not belong to `c` or the voltage of a thyristor
/// was not recorded.
pub fn turn_offs(c: &Circuit, res: &SwitchingResult, periodic: bool) -> Result<Vec<TurnOff>> {
    let mut out = Vec::new();
    for (j, e) in c.elements.iter().enumerate() {
        let ElementKind::Thyristor { t_q, v_t0, .. } = e.kind else {
            continue;
        };
        let (n, on) = (res.times.len(), res.on_states.get(j));
        let v = [e.a, e.b].map(|node| {
            let known = node.0 == 0 || res.node_voltages.len() >= node.0;
            if known {
                res.voltage(node)
            } else {
                Vec::new()
            }
        });
        let (Some(on), true) = (on, n > 0 && v.iter().all(|v| v.len() == n)) else {
            return Err(Error::InvalidParameter(format!(
                "turn-off time of {}: its voltage was not recorded",
                e.name
            )));
        };
        if on.len() != n {
            return Err(Error::InvalidParameter(format!(
                "turn-off time of {}: its states were not recorded",
                e.name
            )));
        }
        let forward = Forward {
            times: &res.times,
            v: v[0].iter().zip(&v[1]).map(|(a, b)| a - b).collect(),
            on,
            abs_tol: res.abs_tol,
            v_t0,
        };
        let span = res.times[n - 1] - res.times[0];
        for ev in res.events.iter().filter(|ev| ev.element == j && !ev.on) {
            // The point after the event: the second one at its time.
            let from = res.times.partition_point(|&t| t <= ev.t).max(1) - 1;
            let hold_off = forward.hold_off(from, ev.t, periodic.then_some(span), t_q);
            out.push(TurnOff {
                element: j,
                t: ev.t,
                hold_off,
                t_q,
                violated: hold_off.is_some_and(|t| t < t_q),
            });
        }
    }
    out.sort_by(|a, b| a.t.total_cmp(&b.t));
    Ok(out)
}

/// Voltage of a thyristor over time.
struct Forward<'a> {
    times: &'a [f64],
    /// Voltage anode to cathode in V.
    v: Vec<f64>,
    on: &'a [bool],
    /// Voltage in V up to which the voltage counts as zero.
    abs_tol: f64,
    /// Threshold voltage V_T0 of the thyristor in V.
    v_t0: f64,
}

/// Time in s after the end of the current in which a positive voltage is still the remainder of the on-state
/// voltage: far below any turn-off time, and longer than an RC snubber takes for the rest of the current that the
/// located event leaves.
const REMAINDER: f64 = 1e-6;

impl Forward<'_> {
    /// Hold-off time in s ([`TurnOff::hold_off`]) after a turn-off at `t_off` (s), the point `from`. `span`: the
    /// length of the period in s if the waveforms go on at their start.
    fn hold_off(&self, from: usize, t_off: f64, span: Option<f64>, t_q: f64) -> Option<f64> {
        let n = self.times.len();
        let wrapped = span.map_or(0..0, |_| 0..from + 1);
        // Points (time in s, voltage in V, conducting) from the turn-off on.
        let point = |p: usize, dt: f64| (self.times[p] + dt, self.v[p], self.on[p]);
        let points = || {
            (from..n)
                .map(|p| point(p, 0.0))
                .chain(wrapped.clone().map(|p| point(p, span.unwrap_or(0.0))))
        };
        // The located end of the current leaves a small rest of it, hence 1 % more.
        let limit = 1.01 * self.v_t0 + self.abs_tol;
        // The remainder falls to zero, or it is the start of a forward voltage.
        let reverse = points().enumerate().find(|&(k, (t, v, on))| {
            v <= self.abs_tol || (v > limit && t > t_off + REMAINDER) || (k > 0 && on)
        })?;
        let (end, k) = match reverse {
            (k, (_, v, _)) if v > self.abs_tol => (t_off, k),
            (k, before) => self.first_forward(points().enumerate().skip(k), before)?,
        };
        // Below this voltage the solver may still wait for V_T0 with a gate pulse.
        let peak = self.v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let clear = self.v_t0 + 0.01 * peak;
        let hold_off = (end - t_off).max(0.0);
        let fired_again = || {
            (points().skip(k).find(|&(_, v, on)| on || v.abs() > clear))
                .is_some_and(|(_, _, on)| on)
        };
        (hold_off >= t_q || !fired_again()).then_some(hold_off)
    }

    /// Time in s of the first forward voltage of `points`, linear between them, and the index of the point
    /// behind it. `before`: a point without forward voltage.
    fn first_forward(
        &self,
        points: impl Iterator<Item = (usize, (f64, f64, bool))>,
        mut before: (f64, f64, bool),
    ) -> Option<(f64, usize)> {
        for (k, (t, v, on)) in points {
            if v > self.abs_tol && !on {
                // From a voltage that is zero already, the whole segment is forward.
                let part = (-before.1 / (v - before.1)).clamp(0.0, 1.0);
                return Some((before.0 + (t - before.0) * part, k));
            }
            if on && t > before.0 {
                return Some((before.0, k));
            }
            before = (t, v, on);
        }
        None
    }
}
