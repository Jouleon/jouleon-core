//! Flyback converter (coupled inductor, RCD clamp), simulation mode 1.
//!
//! Circuit: primary switch S from the undotted end of the primary winding to ground,
//! coupled inductor N_p:N_s (magnetizing inductance L_m and leakage L_lk referred to the
//! primary), RCD clamp across the primary winding (clamp voltage V_cl), output rectifier
//! (diode, or a MOSFET as synchronous rectifier, [`DiodeParams::synchronous_rectifier`]) and
//! output capacitor. The turns ratio is n = N_p/N_s.
//!
//! # Model (ideal elements, constant input and output voltage)
//!
//! Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed. (2020), ch. 6
//! (flyback converter, derived from the buck-boost; the book's M = n·D/(1 − D) with its 1:n
//! = N_p:N_s is M = D/((1 − D)·n) with n = N_p/N_s here) and ch. 5 (DCM of the buck-boost,
//! M = D/√K with K = 2·L/(R·T_s), here L = L_m referred to the primary and R = V_out/I_out),
//! extended by the series leakage inductance L_lk of the primary:
//!
//! - **On-time** D·T: the primary current equals the magnetizing current and rises with
//!   V_in/(L_m + L_lk) (the leakage divides the input voltage, k = L_m/(L_m + L_lk)); the
//!   rectifier blocks V_in/n + V_out.
//! - **Off-time**: the magnetizing current flows in the secondary (×n) and falls with
//!   n·V_out/L_m. The leakage current is reset into the clamp: the primary current falls from
//!   I_pk to 0 with (V_cl − n·V_out)/L_lk, so the clamp absorbs
//!   E_cl = ½·L_lk·I_pk²·V_cl/(V_cl − n·V_out) per period (the leakage energy plus the
//!   magnetizing energy n·V_out·∫i_p dt = ½·L_lk·I_pk²·n·V_out/(V_cl − n·V_out) that flows
//!   into the clamp during the reset t_r = L_lk·I_pk/(V_cl − n·V_out), since the clamp
//!   absorbs V_cl·½·I_pk·t_r). The switch blocks V_in + V_cl during the
//!   reset (V_in + n·V_out without leakage).
//! - **CCM** (volt-second balance on L_m): k·V_in·D = n·V_out·(1 − D), so
//!   D = n·V_out/(k·V_in + n·V_out); magnetizing current with mid value
//!   I_m = I_out/(n·(1 − D)) and ripple ΔI = V_in·D·T/(L_m + L_lk) (charge balance of the
//!   output; the reset interval t_r = L_lk·I_pk/(V_cl − n·V_out) is neglected here).
//! - **DCM** (when the CCM valley I_m − ΔI/2 would be negative): the magnetizing energy
//!   ½·L_m·I_pk² reaches zero every period; the output receives it minus the part that the
//!   reset diverts into the clamp, ½·L_lk·I_pk²·n·V_out/(V_cl − n·V_out), so
//!   I_pk² = 2·V_out·I_out·T/(L_m − L_lk·n·V_out/(V_cl − n·V_out)), D = I_pk·(L_m + L_lk)/(V_in·T)
//!   and the demagnetization lasts D_2·T = L_m·I_pk/(n·V_out). With L_lk = 0 this is
//!   M = D/√K.
//!
//! # Losses
//!
//! - Switch: conduction R_DS(on)(T_j)·I_rms² (trapezoid I_v → I_pk over D·T in CCM, triangle
//!   0 → I_pk in DCM); hard turn-off at I_pk against V_in + V_cl (V_in + n·V_out without
//!   leakage). Turn-on: with L_lk > 0 the leakage limits di/dt and the switch turns on at
//!   zero current (the rectifier current falls with the same leakage, no recovery); the
//!   capacitive turn-on loss (C_oss) is outside the model. With L_lk = 0 in CCM the turn-on is
//!   hard at I_v against V_in + n·V_out and the rectifier recovers at n·I_v against
//!   V_in/n + V_out. DCM turns on at zero current.
//! - Rectifier: V_F0(T_j)·I_out + r_F(T_j)·I_rms² (Graovac/Pürschel) with the secondary
//!   current n·i_m (trapezoid over (1 − D)·T in CCM, triangle over D_2·T in DCM); its average
//!   is I_out exactly (charge balance).
//! - **DCM with leakage, exact rectifier current.** During the reset t_r the clamp holds the
//!   primary at −V_cl, L_m sees −n·V_out (the secondary conducts) and L_lk the rest
//!   −(V_cl − n·V_out), so i_m falls at n·V_out/L_m and the primary current
//!   i_p = I_pk − (V_cl − n·V_out)·t/L_lk at its own slope. The secondary carries the
//!   difference n·(i_m − i_p), a linear rise from 0 to I_s = n·i_m(t_r) =
//!   n·(I_pk − n·V_out·t_r/L_m); afterwards it falls at n²·V_out/L_m to zero. The
//!   demagnetization ends at t_r + L_m·i_m(t_r)/(n·V_out) = L_m·I_pk/(n·V_out) = D_2·T, as
//!   without the reset. So the rectifier current is a triangle 0 → I_s → 0 over D_2·T:
//!   I_rms² = I_s²·D_2/3 and I_avg = I_s·D_2/2, which equals I_out by the DCM energy
//!   balance above (I_s = n·I_pk·κ/L_m with κ = L_m − L_lk·n·V_out/(V_cl − n·V_out), so
//!   I_s·D_2/2 = κ·I_pk²/(2·V_out·T) = I_out). In DCM the model is therefore exact for the
//!   ideal circuit (the turn-on is at zero current, so there is no turn-on commutation).
//! - Clamp: E_cl·f_sw (dissipated in the clamp resistor, reported separately).
//!
//! The energies scale linearly like [`MosfetParams::switching_loss`]. In CCM the reset
//! interval and the turn-on commutation (both ≈ L_lk·I/ΔV) are neglected in the current
//! waveforms; their relative effect on the RMS currents is of order t_r/T.

use serde::{Deserialize, Serialize};

use crate::losses::{DiodeParams, Losses, MosfetParams};
use crate::{Error, Result};

/// Operating point of the flyback converter (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlybackOperatingPoint {
    /// Input DC voltage in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage in V (finite, > 0).
    pub v_out: f64,
    /// Output (load) DC current in A (finite, ≥ 0).
    pub i_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Magnetizing inductance referred to the primary in H (finite, > 0); CCM or DCM
    /// follows from it.
    pub l_m: f64,
    /// Leakage inductance referred to the primary in H (finite, ≥ 0); 0: no clamp loss.
    pub l_lk: f64,
    /// Clamp voltage of the RCD clamp in V (finite, > n·v_out); unused for l_lk = 0.
    pub v_clamp: f64,
    /// Switching frequency in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Conduction mode of the magnetizing current.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlybackMode {
    /// Continuous conduction mode: the magnetizing current never reaches zero.
    Continuous,
    /// Discontinuous conduction mode: the magnetizing current is zero for part of the period.
    Discontinuous,
}

/// Ideal waveforms of the flyback converter at an operating point (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlybackWaveforms {
    /// Conduction mode.
    pub mode: FlybackMode,
    /// Duty cycle D of the switch (dimensionless, 0 ≤ D < 1).
    pub duty: f64,
    /// Fraction D_2 of the period in which the rectifier conducts (dimensionless):
    /// 1 − D in CCM, L_m·I_pk/(n·V_out·T) in DCM.
    pub d2: f64,
    /// Primary (magnetizing) current at the switch turn-on in A (0 in DCM).
    pub i_valley: f64,
    /// Primary (magnetizing) current at the switch turn-off in A.
    pub i_peak: f64,
    /// Mean magnetizing (= primary) current during the on-time, (I_v + I_pk)/2, in A (the
    /// on-time current is a ramp from I_v to I_pk; I_pk/2 in DCM).
    pub i_m_on_avg: f64,
    /// True when the switch turns on at zero current: with leakage (L_lk > 0 limits the
    /// di/dt of the primary current, which rises from zero while the rectifier current falls
    /// to zero through the same leakage, so the rectifier also turns off at zero current
    /// without reverse recovery) or in DCM (the magnetizing current is zero at turn-on).
    /// False only for CCM without leakage: hard turn-on at I_v and recovery of the rectifier
    /// at n·I_v. Module docs ("Losses").
    pub zero_current_turn_on: bool,
    /// Switch (drain → source) current at its turn-on in A: 0 when
    /// [`Self::zero_current_turn_on`], else I_v.
    pub i_switch_on: f64,
    /// Switch current at its (hard) turn-off in A: I_pk.
    pub i_switch_off: f64,
    /// Rectifier (forward) current at its turn-on in A: n·I_pk without leakage (the
    /// magnetizing current commutates instantly to the secondary); 0 with leakage (the
    /// secondary current rises from zero while the clamp resets the leakage current).
    pub i_rectifier_on: f64,
    /// Rectifier (forward) current at its turn-off in A: 0 when
    /// [`Self::zero_current_turn_on`] (DCM, or the leakage commutation lets it fall to zero),
    /// else n·I_v (CCM without leakage, hard commutation with reverse recovery).
    pub i_rectifier_off: f64,
    /// Peak rectifier (secondary) current in A: n·I_pk, except in DCM with leakage, where
    /// the secondary current only reaches n·i_m(t_r) = n·(I_pk − n·V_out·t_r/L_m) at the end
    /// of the leakage reset t_r = L_lk·I_pk/(V_cl − n·V_out) (module docs).
    pub i_rectifier_peak: f64,
    /// Duration of the leakage reset t_r = L_lk·I_pk/(V_cl − n·V_out) in s (0 without
    /// leakage): the clamp conducts, the primary current falls from I_pk to zero.
    pub t_reset: f64,
    /// RMS switch current in A.
    pub i_switch_rms: f64,
    /// Average switch current in A.
    pub i_switch_avg: f64,
    /// RMS rectifier current in A.
    pub i_rectifier_rms: f64,
    /// Average rectifier current in A (= I_out).
    pub i_rectifier_avg: f64,
    /// Switch voltage during the off-time (reset) in V: V_in + V_cl, or V_in + n·V_out
    /// without leakage.
    pub v_switch_off: f64,
    /// Reverse voltage of the rectifier during the on-time in V: V_in/n + V_out.
    pub v_rectifier_off: f64,
    /// Clamp power in W: ½·L_lk·I_pk²·V_cl/(V_cl − n·V_out)·f_sw.
    pub p_clamp: f64,
}

/// Mode-1 losses of the flyback converter, in W.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlybackLosses {
    /// Primary switch: conduction and switching (E_on + E_off) loss in W.
    pub switch: Losses,
    /// Output rectifier: conduction and reverse-recovery loss (as `switching`) in W.
    pub rectifier: Losses,
    /// RCD clamp loss in W (dissipated in the clamp resistor).
    pub p_clamp: f64,
}

impl FlybackLosses {
    /// Semiconductor loss of the switch and the rectifier in W (without the clamp).
    pub fn semiconductors(&self) -> f64 {
        self.switch.total() + self.rectifier.total()
    }

    /// Total loss in W: semiconductors plus clamp.
    pub fn total(&self) -> f64 {
        self.semiconductors() + self.p_clamp
    }
}

fn invalid(m: String) -> Error {
    Error::InvalidParameter(format!("flyback operating point: {m}"))
}

impl FlybackOperatingPoint {
    /// Checks the ranges stated on the fields ([`Error::InvalidParameter`]): every field
    /// finite, v_in, v_out, n, l_m, f_sw > 0, i_out ≥ 0, l_lk ≥ 0 and, for l_lk > 0,
    /// v_clamp > n·v_out (V).
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("v_in", self.v_in),
            ("v_out", self.v_out),
            ("i_out", self.i_out),
            ("n", self.n),
            ("l_m", self.l_m),
            ("l_lk", self.l_lk),
            ("v_clamp", self.v_clamp),
            ("f_sw", self.f_sw),
        ];
        if let Some((name, x)) = fields.iter().find(|(_, x)| !x.is_finite()) {
            return Err(invalid(format!("{name} = {x} must be finite")));
        }
        for (name, x) in [
            ("v_in (V)", self.v_in),
            ("v_out (V)", self.v_out),
            ("n", self.n),
            ("l_m (H)", self.l_m),
            ("f_sw (Hz)", self.f_sw),
        ] {
            if x <= 0.0 {
                return Err(invalid(format!("{name} = {x} must be > 0")));
            }
        }
        if self.i_out < 0.0 || self.l_lk < 0.0 {
            return Err(invalid("i_out (A) and l_lk (H) must be >= 0".into()));
        }
        if self.l_lk > 0.0 && self.v_clamp <= self.n * self.v_out {
            return Err(invalid(format!(
                "v_clamp = {} V must exceed the reflected output voltage n·v_out = {} V",
                self.v_clamp,
                self.n * self.v_out
            )));
        }
        Ok(())
    }

    /// Output power V_out·I_out in W.
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("flyback p_out", self.v_out * self.i_out)
    }

    /// Reflected output voltage n·V_out in V.
    fn v_reflected(&self) -> f64 {
        self.n * self.v_out
    }

    /// Ideal waveforms at this operating point (module docs).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point, or in DCM when the clamp
    /// would take more energy than L_m stores (L_lk·n·V_out/(V_cl − n·V_out) ≥ L_m) or the
    /// switch and the rectifier together would need more than one period (D + D_2 > 1).
    pub fn waveforms(&self) -> Result<FlybackWaveforms> {
        self.validate()?;
        let (l_m, l_lk, f, n) = (self.l_m, self.l_lk, self.f_sw, self.n);
        let t = 1.0 / f;
        let v_r = self.v_reflected();
        let k = l_m / (l_m + l_lk);
        // CCM candidate (volt-second balance on L_m).
        let d = v_r / (k * self.v_in + v_r);
        let i_mid = self.i_out / (n * (1.0 - d));
        let d_i = self.v_in * d * t / (l_m + l_lk);
        let i_valley = i_mid - 0.5 * d_i;
        let (mode, d, d2, i_v, i_pk) = if i_valley >= 0.0 {
            (
                FlybackMode::Continuous,
                d,
                1.0 - d,
                i_valley,
                i_mid + 0.5 * d_i,
            )
        } else {
            let diverted = if l_lk > 0.0 {
                l_lk * v_r / (self.v_clamp - v_r)
            } else {
                0.0
            };
            if diverted >= l_m {
                return Err(invalid(format!(
                    "the clamp takes the whole magnetizing energy (L_lk·n·V_out/(V_cl − \
                     n·V_out) = {diverted} H ≥ L_m = {l_m} H): raise v_clamp"
                )));
            }
            let i_pk = (2.0 * self.v_out * self.i_out * t / (l_m - diverted)).sqrt();
            let d = i_pk * (l_m + l_lk) / (self.v_in * t);
            let d2 = l_m * i_pk / (v_r * t);
            if d + d2 > 1.0 {
                return Err(invalid(format!(
                    "no consistent conduction mode (DCM duty {d} + demagnetization {d2} > 1)"
                )));
            }
            (FlybackMode::Discontinuous, d, d2, 0.0, i_pk)
        };
        // Trapezoid from a to b over the fraction x of the period: mean (a + b)/2·x,
        // mean square x·(a² + a·b + b²)/3.
        let trap_ms = |a: f64, b: f64, x: f64| x * (a * a + a * b + b * b) / 3.0;
        let i_switch_rms = trap_ms(i_v, i_pk, d).sqrt();
        let i_switch_avg = 0.5 * (i_v + i_pk) * d;
        let (v_switch_off, p_clamp, t_reset) = if l_lk > 0.0 {
            let e = 0.5 * l_lk * i_pk * i_pk * self.v_clamp / (self.v_clamp - v_r);
            (
                self.v_in + self.v_clamp,
                e * f,
                l_lk * i_pk / (self.v_clamp - v_r),
            )
        } else {
            (self.v_in + v_r, 0.0, 0.0)
        };
        // Secondary peak: n·i_m at the end of the reset in DCM (module docs, exact); the CCM
        // waveform neglects the reset.
        let i_rectifier_peak = if mode == FlybackMode::Discontinuous {
            n * (i_pk - v_r * t_reset / l_m)
        } else {
            n * i_pk
        };
        let i_rectifier_rms = trap_ms(i_rectifier_peak, n * i_v, d2).sqrt();
        let zero_current_turn_on = l_lk > 0.0 || mode == FlybackMode::Discontinuous;
        let w = FlybackWaveforms {
            mode,
            duty: d,
            d2,
            i_valley: i_v,
            i_peak: i_pk,
            i_m_on_avg: 0.5 * (i_v + i_pk),
            zero_current_turn_on,
            i_switch_on: if zero_current_turn_on { 0.0 } else { i_v },
            i_switch_off: i_pk,
            i_rectifier_on: if l_lk > 0.0 { 0.0 } else { n * i_pk },
            i_rectifier_off: if zero_current_turn_on { 0.0 } else { n * i_v },
            i_rectifier_peak,
            t_reset,
            i_switch_rms,
            i_switch_avg,
            i_rectifier_rms,
            i_rectifier_avg: self.i_out,
            v_switch_off,
            v_rectifier_off: self.v_in / n + self.v_out,
            p_clamp,
        };
        let all = [
            w.duty,
            w.d2,
            w.i_peak,
            w.i_switch_rms,
            w.i_rectifier_rms,
            w.p_clamp,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(w)
        } else {
            Err(invalid(format!(
                "waveforms are not finite (overflow): {w:?}"
            )))
        }
    }

    /// Mode-1 losses at the junction temperatures `t_j` = (switch, rectifier) in °C with the
    /// primary MOSFET `switch` and the rectifier `rectifier` (a diode, or
    /// [`DiodeParams::synchronous_rectifier`] for a MOSFET). Model in the module docs.
    ///
    /// # Errors
    ///
    /// Those of [`Self::waveforms`], [`MosfetParams::validate`], [`DiodeParams::validate`]
    /// and of the temperature models (junction temperature not finite or below −273.15 °C,
    /// negative on-state resistance); [`Error::InvalidParameter`] for a non-finite result.
    pub fn losses(
        &self,
        switch: &MosfetParams,
        rectifier: &DiodeParams,
        t_j: (f64, f64),
    ) -> Result<FlybackLosses> {
        let w = self.waveforms()?;
        switch.validate()?;
        rectifier.validate()?;
        let f = self.f_sw;
        let hard_on = !w.zero_current_turn_on;
        let e = |e_ref: f64, i: f64, v: f64| e_ref * (i / switch.i_ref) * (v / switch.v_ref);
        let mut e_sw = e(switch.e_off_ref, w.i_switch_off, w.v_switch_off);
        if hard_on {
            e_sw += e(switch.e_on_ref, w.i_switch_on, w.v_switch_off);
        }
        let sw = Losses {
            conduction: switch.r_ds_on_checked(t_j.0)? * w.i_switch_rms.powi(2),
            switching: f * e_sw,
        };
        let rec = if hard_on {
            rectifier.recovery_loss(w.i_rectifier_off, w.v_rectifier_off, f, t_j.1)?
        } else {
            0.0
        };
        let rect = Losses {
            conduction: rectifier.conduction_loss(w.i_rectifier_avg, w.i_rectifier_rms, t_j.1)?,
            switching: rec,
        };
        let l = FlybackLosses {
            switch: sw,
            rectifier: rect,
            p_clamp: w.p_clamp,
        };
        let all = [
            l.switch.conduction,
            l.switch.switching,
            l.rectifier.conduction,
            l.rectifier.switching,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(l)
        } else {
            Err(invalid(format!("losses are not finite (overflow): {l:?}")))
        }
    }
}

/// Mode-1 losses of the flyback converter at `op` ([`FlybackOperatingPoint::losses`]).
///
/// # Errors
///
/// As [`FlybackOperatingPoint::losses`].
pub fn flyback_losses(
    op: &FlybackOperatingPoint,
    switch: &MosfetParams,
    rectifier: &DiodeParams,
    t_j: (f64, f64),
) -> Result<FlybackLosses> {
    op.losses(switch, rectifier, t_j)
}
