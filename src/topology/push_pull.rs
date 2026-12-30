//! Push-pull converter (centre-tapped primary and secondary), simulation mode 1.
//!
//! Circuit: two primary switches S_a, S_b, each from one end of a centre-tapped primary to
//! ground (centre tap at V_in), centre-tapped secondary with two rectifiers (diodes, or
//! MOSFETs as synchronous rectifiers, [`DiodeParams::synchronous_rectifier`]) and an output
//! LC filter. n = N_p/N_s is the ratio of one primary half over one secondary half.
//!
//! # Model (ideal transformer, CCM of the output inductor)
//!
//! Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed. (2020), ch. 6
//! (push-pull isolated buck converter): each switch conducts for D·T_s per switching period
//! T_s = 1/f_sw (0 < D < ½, the two on-times are half a period apart), the rectified
//! secondary voltage is V_in/n during both on-times and 0 in between, so the output inductor
//! sees the frequency 2·f_sw and V_out = 2·D·V_in/n, i.e. D = n·V_out/(2·V_in) (the book's
//! M = 2·n·D with its 1:n = N_p:N_s). Magnetizing current and leakage are neglected.
//!
//! - Output inductor: valley I_v = I_out − ΔI/2, peak I_p = I_out + ΔI/2 (CCM needs
//!   I_v ≥ 0); trapezoidal current over every interval, mean square I_out² + ΔI²/12.
//! - Switch a (and b): i_L/n during its own D·T: I_rms² = D·(I_out² + ΔI²/12)/n²; hard
//!   turn-on at I_v/n against V_in and hard turn-off at I_p/n against the blocking voltage
//!   2·V_in. The drain voltage of a switch is 0 during its own on-time, 2·V_in during the
//!   on-time of the other switch (V_in plus the reflected V_in of the other half) and V_in
//!   while both are off (both rectifiers conduct, the transformer voltage is zero; Erickson &
//!   Maksimović, 3rd ed., ch. 6, push-pull waveforms). With D < ½ every turn-on follows such
//!   a freewheeling interval, so the turn-on commutates V_in. The turn-off energy is scaled
//!   at 2·V_in: the leakage inductance (not in these waveforms) has to move the rectifier
//!   current from one secondary half to the other and drives the drain above V_in (to 2·V_in
//!   or the clamp); simulation mode 3 ([`crate::circuit::templates::PushPullTemplate`]) uses
//!   the same commutation voltage.
//! - Leakage at the turn-on: the load current reaches the switch through the leakage, which takes part
//!   of V_in during the rise. [`PushPullOperatingPoint::losses_with_leakage`] scales E_on with
//!   [`leakage_turn_on_factor`] of the loop inductance ([`push_pull_loop_inductance`]); [`PushPullOperatingPoint::losses`] is the hard limit without leakage.
//!   [`PushPullOperatingPoint::assumed_leakage`] is the value of the circuit template. The energy of the
//!   leakage goes to the clamp at every turn-off ([`PushPullOperatingPoint::clamp_loss`]).
//! - Rectifier a (and b): i_L during the on-time of switch a, i_L/2 during both freewheeling
//!   intervals (both rectifiers conduct and share the current, the ideal transformer has
//!   zero ampere-turns), 0 during the on-time of switch b: I_avg = I_out/2,
//!   I_rms² = (I_out² + ΔI²/12)·(D + (½ − D)/2). Rectifier b turns off when switch a turns
//!   on, at the commutated current I_v/2 against 2·V_in/n (reverse recovery once per period
//!   per rectifier).
//!
//! The energies scale linearly like [`MosfetParams::switching_loss`]; conduction of the
//! rectifiers is V_F0(T_j)·I_avg + r_F(T_j)·I_rms² (Graovac/Pürschel).

use serde::{Deserialize, Serialize};

use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{
    leakage_turn_on_factor, DiodeParams, Losses, MosfetParams, TurnOnBasis, T_J_RISE,
};
use crate::{Error, Result};

/// Inductance in H of the loop in which the switch current commutates, for the total leakage `l_lk` (H,
/// referred to one primary half; half of it on each primary half, l_lk/(2·n²) on each secondary half).
///
/// While both rectifiers conduct, i_a − i_b = n·i_p (ampere-turns) with the primary current i_p. The loop
/// through both secondary halves gives 2·v_s = (l_lk/(2·n²))·d(i_a − i_b)/dt, so the voltage of one half is
/// v_s = l_lk/(4·n)·di_p/dt. With n·v_s in the primary loop: V = l_lk/2·di_p/dt + l_lk/4·di_p/dt =
/// 0.75·l_lk·di_p/dt. The same inductance resets into the clamp at the turn-off.
pub fn push_pull_loop_inductance(l_lk: f64) -> f64 {
    0.75 * l_lk
}

/// Operating point of the push-pull converter (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PushPullOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > 0, below V_in/n: D < ½).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ ΔI/2: CCM).
    pub i_out: f64,
    /// Turns ratio N_p/N_s of one primary half winding over one secondary half winding
    /// (dimensionless, finite, > 0).
    pub n: f64,
    /// Peak-to-peak output inductor ripple current in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency of each switch in Hz (finite, > 0); the output inductor sees
    /// 2·f_sw.
    pub f_sw: f64,
}

/// Ideal current and voltage waveform quantities of the push-pull converter at an operating
/// point ([`PushPullOperatingPoint::waveforms`], closed forms in the module docs). Both switches
/// (and both rectifiers) carry the same quantities, shifted by half a period. Currents are
/// unsigned magnitudes in the device's conducting direction (switch: drain → source,
/// rectifier: forward).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PushPullWaveforms {
    /// Duty cycle D = n·V_out/(2·V_in) of each switch (dimensionless, 0 < D < ½).
    pub duty: f64,
    /// Output inductor valley current I_v = I_out − ΔI/2 in A (≥ 0).
    pub i_valley: f64,
    /// Output inductor peak current I_p = I_out + ΔI/2 in A.
    pub i_peak: f64,
    /// Average input current V_out·I_out/V_in = 2·D·I_out/n in A (lossless converter; the two
    /// switches together).
    pub i_in_avg: f64,
    /// Average current of each switch D·I_out/n in A.
    pub i_switch_avg: f64,
    /// RMS current of each switch √(D·(I_out² + ΔI²/12))/n in A.
    pub i_switch_rms: f64,
    /// Switch current at its (hard) turn-on, I_v/n, in A; the turn-on commutates V_in (the
    /// drain voltage of the freewheeling interval before it, module docs).
    pub i_switch_on: f64,
    /// Switch current at its (hard) turn-off, I_p/n, in A.
    pub i_switch_off: f64,
    /// Blocking voltage of an off switch, 2·V_in, in V (during the on-time of the other
    /// switch); also the commutation voltage of the turn-off (module docs).
    pub v_switch_off: f64,
    /// Average forward current of each rectifier I_out/2 in A.
    pub i_rectifier_avg: f64,
    /// RMS forward current of each rectifier √((I_out² + ΔI²/12)·(D + (½ − D)/2)) in A.
    pub i_rectifier_rms: f64,
    /// Rectifier current at its turn-on (the other switch turns off and the freewheeling
    /// interval starts with both rectifiers sharing I_p), I_p/2, in A.
    pub i_rectifier_on: f64,
    /// Rectifier current at its turn-off (the other switch turns on and commutates the
    /// freewheeling share I_v/2 to the other rectifier), I_v/2, in A.
    pub i_rectifier_off: f64,
    /// Reverse voltage of an off rectifier, 2·V_in/n, in V.
    pub v_rectifier_off: f64,
}

/// Mode-1 losses of the push-pull converter, in W, per position (a, b).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PushPullLosses {
    /// Primary switches a and b: conduction and switching loss in W.
    pub switches: [Losses; 2],
    /// Rectifiers a and b: conduction and reverse-recovery loss (as `switching`) in W.
    pub rectifiers: [Losses; 2],
}

impl PushPullLosses {
    /// Total semiconductor loss in W.
    pub fn total(&self) -> f64 {
        self.switches
            .iter()
            .chain(&self.rectifiers)
            .map(Losses::total)
            .sum()
    }
}

fn invalid(m: String) -> Error {
    Error::InvalidParameter(format!("push-pull operating point: {m}"))
}

impl PushPullOperatingPoint {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("v_in", self.v_in),
            ("v_out", self.v_out),
            ("i_out", self.i_out),
            ("n", self.n),
            ("i_ripple", self.i_ripple),
            ("f_sw", self.f_sw),
        ];
        if let Some((name, x)) = fields.iter().find(|(_, x)| !x.is_finite()) {
            return Err(invalid(format!("{name} = {x} must be finite")));
        }
        for (name, x) in [
            ("v_in (V)", self.v_in),
            ("v_out (V)", self.v_out),
            ("n", self.n),
            ("f_sw (Hz)", self.f_sw),
        ] {
            if x <= 0.0 {
                return Err(invalid(format!("{name} = {x} must be > 0")));
            }
        }
        if self.i_ripple < 0.0 {
            return Err(invalid("i_ripple (A) must be >= 0".into()));
        }
        if self.v_out >= self.v_in / self.n {
            return Err(invalid(format!(
                "v_out = {} V must be below V_in/n = {} V (duty D < 1/2 per switch)",
                self.v_out,
                self.v_in / self.n
            )));
        }
        if self.i_out < 0.5 * self.i_ripple {
            return Err(invalid(format!(
                "i_out = {} A below i_ripple/2 = {} A: the output inductor would enter DCM, \
                 which the model does not cover",
                self.i_out,
                0.5 * self.i_ripple
            )));
        }
        Ok(())
    }

    /// Duty cycle D = n·V_out/(2·V_in) of each switch (dimensionless, 0 < D < ½).
    pub fn duty(&self) -> f64 {
        self.n * self.v_out / (2.0 * self.v_in)
    }

    /// Output power V_out·I_out in W.
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("push-pull p_out", self.v_out * self.i_out)
    }

    /// Output inductance in H that gives the ripple ΔI (> 0):
    /// L = (V_in/n − V_out)·D/(ΔI·f_sw) (rising slope over the on-time D·T).
    pub fn output_inductance(&self) -> Result<f64> {
        self.validate()?;
        if self.i_ripple <= 0.0 {
            return Err(invalid(
                "i_ripple must be > 0 A to size the output inductor".into(),
            ));
        }
        crate::passives::finite(
            "push-pull output inductance (H)",
            (self.v_in / self.n - self.v_out) * self.duty() / (self.i_ripple * self.f_sw),
        )
    }

    /// Total leakage inductance in H, referred to one primary half, that the circuit template assumes
    /// when it is not known: 10⁻³·n²·L_out
    /// ([`PUSH_PULL_LEAKAGE_FACTOR`](crate::circuit::templates::PUSH_PULL_LEAKAGE_FACTOR)), at most
    /// 10⁻³·V_in·n/(I_out·f_sw)
    /// ([`PUSH_PULL_LEAKAGE_LIMIT`](crate::circuit::templates::PUSH_PULL_LEAKAGE_LIMIT)), which also holds for
    /// ΔI = 0. A guess: a transformer can have several times more. 0 without current and ripple.
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn assumed_leakage(&self) -> Result<f64> {
        self.validate()?;
        use crate::circuit::templates::{PUSH_PULL_LEAKAGE_FACTOR, PUSH_PULL_LEAKAGE_LIMIT};
        let limit = PUSH_PULL_LEAKAGE_LIMIT * self.v_in * self.n / (self.i_out * self.f_sw);
        if self.i_ripple == 0.0 {
            return Ok(if limit.is_finite() { limit } else { 0.0 });
        }
        let l = PUSH_PULL_LEAKAGE_FACTOR * self.n * self.n * self.output_inductance()?;
        Ok(l.min(limit))
    }

    /// Loss of the drain clamps in W for the leakage `l_lk` (H, finite, ≥ 0, referred to one primary
    /// half): at every turn-off the loop inductance L ([`push_pull_loop_inductance`]) with the current I_off
    /// resets against V_cl − V_in into the clamp, P = 2·f_sw·½·L·I_off²·V_cl/(V_cl − V_in) with the clamp
    /// voltage V_cl = 3·V_in of the circuit template
    /// ([`PUSH_PULL_CLAMP_FACTOR`](crate::circuit::templates::PUSH_PULL_CLAMP_FACTOR)·2·V_in). Not part of
    /// the semiconductor losses.
    ///
    /// # Errors
    ///
    /// Those of [`Self::waveforms`], [`Error::InvalidParameter`] for an invalid `l_lk`,
    /// [`Error::NonFinite`] for an overflow.
    pub fn clamp_loss(&self, l_lk: f64) -> Result<f64> {
        if !(l_lk.is_finite() && l_lk >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "push-pull l_lk = {l_lk} H must be finite and >= 0"
            )));
        }
        let i = self.waveforms()?.i_switch_off;
        // V_cl/(V_cl − V_in) with V_cl = k·V_in.
        let k = 2.0 * crate::circuit::templates::PUSH_PULL_CLAMP_FACTOR;
        let p = self.f_sw * push_pull_loop_inductance(l_lk) * i * i * k / (k - 1.0);
        if !p.is_finite() {
            return Err(Error::NonFinite(format!("push-pull clamp loss: {p} W")));
        }
        Ok(p)
    }

    /// Ideal waveform quantities (closed forms of the module docs, Erickson & Maksimović,
    /// 3rd ed., ch. 6, push-pull isolated buck): output inductor trapezoid I_v … I_p, switch
    /// currents i_L/n during D·T, rectifier currents i_L during the own on-time and i_L/2 in
    /// both freewheeling intervals.
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`]; [`Error::InvalidParameter`] for a non-finite result.
    pub fn waveforms(&self) -> Result<PushPullWaveforms> {
        self.validate()?;
        let d = self.duty();
        let (i, di, n) = (self.i_out, self.i_ripple, self.n);
        // Mean square of the output inductor current (trapezoid I_v → I_p, mean I_out).
        let ms = i * i + di * di / 12.0;
        let (i_v, i_p) = (i - 0.5 * di, i + 0.5 * di);
        let w = PushPullWaveforms {
            duty: d,
            i_valley: i_v,
            i_peak: i_p,
            i_in_avg: 2.0 * d * i / n,
            i_switch_avg: d * i / n,
            i_switch_rms: (d * ms).sqrt() / n,
            i_switch_on: i_v / n,
            i_switch_off: i_p / n,
            v_switch_off: 2.0 * self.v_in,
            i_rectifier_avg: 0.5 * i,
            i_rectifier_rms: (ms * (d + 0.5 * (0.5 - d))).sqrt(),
            i_rectifier_on: 0.5 * i_p,
            i_rectifier_off: 0.5 * i_v,
            v_rectifier_off: 2.0 * self.v_in / n,
        };
        let all = [
            w.i_in_avg,
            w.i_switch_rms,
            w.i_switch_off,
            w.i_rectifier_rms,
            w.v_switch_off,
            w.v_rectifier_off,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(w)
        } else {
            Err(invalid(format!(
                "waveforms are not finite (overflow): {w:?}"
            )))
        }
    }

    /// How the turn-on energies of the two switches fit the rectifier whose current they take over; `None`
    /// without a current at the turn-on. Errors as [`Self::waveforms`].
    pub fn turn_on_basis(
        &self,
        switches: [&MosfetParams; 2],
        rectifiers: [&DiodeParams; 2],
    ) -> Result<[Option<TurnOnBasis>; 2]> {
        let w = self.waveforms()?;
        let on = is_hard_turn_on(w.i_switch_on, w.i_switch_off);
        let basis = |k: usize| switches[k].turn_on_basis(rectifiers[1 - k].freewheel_kind());
        Ok([0, 1].map(|k| on.then(|| basis(k))))
    }

    /// Mode-1 losses at the junction temperatures `t_j` (°C: switch a, switch b, rectifier a,
    /// rectifier b) with the two (equal or different) switches and rectifiers. Model in the
    /// module docs, without leakage (the full turn-on energy).
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`], [`MosfetParams::validate`], [`DiodeParams::validate`] and
    /// of the temperature models; [`Error::InvalidParameter`] for a non-finite result.
    pub fn losses(
        &self,
        switches: [&MosfetParams; 2],
        rectifiers: [&DiodeParams; 2],
        t_j: [f64; 4],
    ) -> Result<PushPullLosses> {
        self.losses_with_leakage(switches, rectifiers, t_j, 0.0)
    }

    /// [`Self::losses`] with the total leakage inductance `l_lk` (H, finite, ≥ 0, referred to one
    /// primary half), which lowers the turn-on energy of the switches (module docs). Conduction, turn-off
    /// and recovery do not change; the clamp loss is separate ([`Self::clamp_loss`]).
    ///
    /// # Errors
    ///
    /// Those of [`Self::losses`] and [`Error::InvalidParameter`] for an invalid `l_lk`.
    pub fn losses_with_leakage(
        &self,
        switches: [&MosfetParams; 2],
        rectifiers: [&DiodeParams; 2],
        t_j: [f64; 4],
        l_lk: f64,
    ) -> Result<PushPullLosses> {
        let w = self.waveforms()?;
        let f = self.f_sw;
        let mut sw = [Losses::default(); 2];
        for (k, m) in switches.iter().enumerate() {
            m.validate()?;
            // Turn-on from the freewheeling interval (drain at V_in), turn-off against the
            // blocking voltage 2·V_in (module docs).
            let (i, v) = (w.i_switch_on, self.v_in);
            let l_loop = push_pull_loop_inductance(l_lk);
            // Switch a takes the current over from rectifier b, switch b from a.
            let kind = rectifiers[1 - k].freewheel_kind();
            let e_on = m.turn_on_energy(t_j[k], kind)?;
            let e_on_25 = m.turn_on_energy(T_J_RISE, kind)?;
            let (_, e_off) = m.switching_energies(t_j[k])?;
            let k_on = leakage_turn_on_factor(e_on_25, m.i_ref, m.v_ref, i, v, l_loop)?;
            let e = (k_on * e_on * w.i_switch_on * self.v_in
                + e_off * w.i_switch_off * w.v_switch_off)
                / (m.i_ref * m.v_ref);
            sw[k] = Losses {
                conduction: m.r_ds_on_checked(t_j[k])? * w.i_switch_rms * w.i_switch_rms,
                switching: f * e,
            };
        }
        let mut rect = [Losses::default(); 2];
        for (k, r) in rectifiers.iter().enumerate() {
            r.validate()?;
            rect[k] = Losses {
                conduction: r.conduction_loss(w.i_rectifier_avg, w.i_rectifier_rms, t_j[2 + k])?,
                switching: r.recovery_loss(w.i_rectifier_off, w.v_rectifier_off, f, t_j[2 + k])?,
            };
        }
        let l = PushPullLosses {
            switches: sw,
            rectifiers: rect,
        };
        let finite = l
            .switches
            .iter()
            .chain(&l.rectifiers)
            .all(|x| x.conduction.is_finite() && x.switching.is_finite());
        if finite {
            Ok(l)
        } else {
            Err(invalid(format!("losses are not finite (overflow): {l:?}")))
        }
    }
}

/// Mode-1 losses of the push-pull converter at `op` ([`PushPullOperatingPoint::losses`]).
///
/// # Errors
///
/// As [`PushPullOperatingPoint::losses`].
pub fn push_pull_losses(
    op: &PushPullOperatingPoint,
    switches: [&MosfetParams; 2],
    rectifiers: [&DiodeParams; 2],
    t_j: [f64; 4],
) -> Result<PushPullLosses> {
    op.losses(switches, rectifiers, t_j)
}
