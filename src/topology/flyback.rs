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
//! - **CCM**, exact for the ideal circuit (v2.11.0, issue #246; derived from the four linear
//!   intervals of the circuit, no literature coefficients). V_r = n·V_out, T = 1/f_sw:
//!   (A) switch on, rectifier off: i_p = i_m rises from I_min to I_pk at V_in/(L_m + L_lk)
//!   during D_eff·T; (B) reset: switch off, clamp and rectifier on, i_p falls from I_pk to 0
//!   at (V_cl − V_r)/L_lk during t_r = L_lk·I_pk/(V_cl − V_r); (C) switch and clamp off, the
//!   rectifier carries n·i_m; (D) turn-on commutation: switch on, rectifier still on, i_p
//!   rises from 0 to I_min at (V_in + V_r)/L_lk during t_c = L_lk·I_min/(V_in + V_r).
//!   In B, C and D L_m sees −V_r, so i_m falls at V_r/L_m. Volt-second balance on L_m:
//!   k·V_in·D_eff = V_r·(1 − D_eff), D_eff = V_r/(k·V_in + V_r),
//!   ΔI = I_pk − I_min = V_in·D_eff·T/(L_m + L_lk), and the gate duty is D = D_eff + t_c/T.
//!   Charge balance of the output (the secondary carries n·(i_m − i_p) during B, C, D):
//!   I_out/n = I_mid·(1 − D_eff) − a_r·I_pk² − a_c·I_min² with I_mid = (I_min + I_pk)/2,
//!   a_r = L_lk/(2T·(V_cl − V_r)) and a_c = L_lk/(2T·(V_in + V_r)) (the triangles
//!   ½·I_pk·t_r and ½·I_min·t_c that i_p takes from i_m). With I_pk,min = I_mid ± ΔI/2:
//!   (a_r + a_c)·I_mid² − [(1 − D_eff) − (a_r − a_c)·ΔI]·I_mid + I_out/n + (a_r + a_c)·ΔI²/4
//!   = 0, smaller root (→ I_out/(n·(1 − D_eff)) for L_lk → 0, the form used without
//!   leakage). CCM iff I_min ≥ 0 (continuous with the DCM formula at I_min = 0, where
//!   t_c = 0); [`Error::InvalidParameter`] for a negative discriminant or t_r > (1 − D)·T.
//!   The input current is the switch current (the clamp returns the reset current to the
//!   input node), so P_in = V_in·I_sw,avg = P_out + P_clamp exactly.
//! - **DCM** (when the CCM valley I_m − ΔI/2 would be negative): the magnetizing energy
//!   ½·L_m·I_pk² reaches zero every period; the output receives it minus the part that the
//!   reset diverts into the clamp, ½·L_lk·I_pk²·n·V_out/(V_cl − n·V_out), so
//!   I_pk² = 2·V_out·I_out·T/(L_m − L_lk·n·V_out/(V_cl − n·V_out)), D = I_pk·(L_m + L_lk)/(V_in·T)
//!   and the demagnetization lasts D_2·T = L_m·I_pk/(n·V_out). With L_lk = 0 this is
//!   M = D/√K.
//!
//! # Losses
//!
//! - Switch: conduction R_DS(on)(T_j)·I_rms² (CCM: ramp 0 → I_min over t_c, trapezoid
//!   I_min → I_pk over D_eff·T, "CCM, exact currents" below; triangle 0 → I_pk in DCM);
//!   hard turn-off at I_pk against V_in + V_cl (V_in + n·V_out without
//!   leakage). Turn-on in CCM: the switch takes I_v against V_in + n·V_out while the current commutates
//!   through L_lk, which leaves E_on(L)/E_on = 1/(1 + L_lk/L_c) of the hard turn-on energy
//!   ([`crate::losses::leakage_turn_on_factor`], an estimate; 1 for L_lk = 0; E_on is the energy measured with a freewheeling
//!   device of the rectifier's kind, [`crate::losses::turn_on`]), and the rectifier recovers from
//!   n·I_on against V_in/n + V_out. The datasheet E_rec is used unchanged; it belongs to the di/dt of the
//!   datasheet, and the leakage gives n·(V_in + n·V_out)/L_lk. DCM turns on at zero current without
//!   recovery.
//! - Output capacitance C_oss ([`FlybackOperatingPoint::c_oss`], 0: left out): its energy ½·C_oss·V² becomes heat in
//!   the channel at every turn-on, with V = V_in + n·V_out in CCM and V = V_in in DCM (the ringing of the idle
//!   interval has decayed; a turn-on in a valley loses less, on a crest more). A datasheet E_off is measured at
//!   the drain terminal and contains the energy that charges C_oss, so only the part above the counted E_off is
//!   added: E = E_on(L) + max(E_off, ½·C_oss·V²). This matters at small currents, where the linear scaling with
//!   the current lets E_off fall below the stored energy.
//! - Rectifier: V_F0(T_j)·I_out + r_F(T_j)·I_rms² (Graovac/Pürschel) with the secondary
//!   current n·(i_m − i_p) (CCM: three linear pieces over (1 − D_eff)·T, below; triangle
//!   over D_2·T in DCM); its average is I_out exactly (charge balance).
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
//! - **CCM, exact currents.** Switch: 0 → I_min over t_c, I_min → I_pk over D_eff·T (turn-on
//!   at zero current, turn-off at I_pk). Rectifier (×n): 0 → i_m(t_r) = I_pk − V_r·t_r/L_m
//!   over t_r, → I_on = I_min + V_r·t_c/L_m over (1 − D)·T − t_r, → 0 over t_c; its mean is
//!   I_out exactly (charge balance above).
//!
//! The energies scale linearly like [`MosfetParams::switching_loss`].

use serde::{Deserialize, Serialize};

use crate::losses::turn_on::is_hard_turn_on;
use crate::losses::{
    leakage_turn_on_factor, DiodeParams, Losses, MosfetParams, TurnOnBasis, T_J_RISE,
};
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
    /// Energy-equivalent output capacitance C_o(er) of the switch plus any external capacitance across it, in F
    /// (finite, ≥ 0; default 0: no capacitive turn-on loss, module docs). Not serialised when 0.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub c_oss: f64,
}

/// Serde helper: `x == 0`.
fn is_zero(x: &f64) -> bool {
    *x == 0.0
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
    /// Duty cycle D of the switch (gate on-time over T, dimensionless, 0 ≤ D < 1). CCM:
    /// D = D_eff + t_c/T, the effective duty plus the turn-on commutation (module docs).
    pub duty: f64,
    /// Effective duty D_eff (dimensionless): fraction of the period in which the
    /// magnetizing current rises, D_eff = n·V_out/(k·V_in + n·V_out) in CCM (volt-second
    /// balance on L_m); equal to [`Self::duty`] in DCM and in CCM without leakage.
    #[serde(default)]
    pub duty_eff: f64,
    /// Turn-on commutation time t_c = L_lk·I_min/(V_in + n·V_out) in s (CCM with leakage;
    /// 0 in DCM and without leakage): the switch is on, the rectifier still conducts and the
    /// primary current rises from 0 to I_min.
    #[serde(default)]
    pub t_commutation: f64,
    /// Magnetizing current at the switch turn-on in A, I_on = I_min + n·V_out·t_c/L_m (the
    /// magnetizing current still falls during the commutation t_c); 0 in DCM. The
    /// rectifier current at the turn-on is n·I_on.
    #[serde(default)]
    pub i_m_turn_on: f64,
    /// Fraction D_2 of the period in which the rectifier conducts (dimensionless):
    /// 1 − D_eff in CCM (reset, off-time and turn-on commutation), L_m·I_pk/(n·V_out·T) in
    /// DCM.
    pub d2: f64,
    /// Minimum magnetizing current I_min in A: the primary current at the end of the turn-on
    /// commutation, where the magnetizing current starts to rise (0 in DCM).
    pub i_valley: f64,
    /// Primary (magnetizing) current at the switch turn-off in A.
    pub i_peak: f64,
    /// Mean magnetizing (= primary) current during its rise D_eff·T, (I_min + I_pk)/2, in A
    /// (a ramp from I_min to I_pk; I_pk/2 in DCM).
    pub i_m_on_avg: f64,
    /// True when the ideal switch turns on at zero current: with leakage (L_lk > 0 limits the
    /// di/dt of the primary current, which rises from zero while the rectifier current falls
    /// to zero through the same leakage) or in DCM (the magnetizing current is zero at turn-on). In CCM a
    /// real switch still has part of its turn-on energy and the rectifier its recovery: the losses count both.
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
    /// Peak rectifier (secondary) current in A: n·i_m(t_r) = n·(I_pk − n·V_out·t_r/L_m) at
    /// the end of the leakage reset t_r = L_lk·I_pk/(V_cl − n·V_out) (module docs); n·I_pk
    /// without leakage.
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
            ("c_oss", self.c_oss),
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
        if self.i_out < 0.0 || self.l_lk < 0.0 || self.c_oss < 0.0 {
            return Err(invalid(
                "i_out (A), l_lk (H) and c_oss (F) must be >= 0".into(),
            ));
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

    /// Switch voltage in V right before the turn-on: V_in + n·V_out in CCM, V_in in DCM (module docs).
    pub(crate) fn v_turn_on(&self, ccm: bool) -> f64 {
        self.v_in + if ccm { self.v_reflected() } else { 0.0 }
    }

    /// Part of the hard turn-on energy that is left when the current `i` in A commutates through the leakage
    /// in CCM (module docs); `e_on_ref` in J at 25 °C, `i_ref` in A and `v_ref` in V.
    pub(crate) fn turn_on_factor(
        &self,
        e_on_ref: f64,
        i_ref: f64,
        v_ref: f64,
        i: f64,
    ) -> Result<f64> {
        leakage_turn_on_factor(e_on_ref, i_ref, v_ref, i, self.v_turn_on(true), self.l_lk)
    }

    /// Energy of C_oss in J that is lost at the turn-on and not part of the turn-off energy `e_off` in J
    /// (module docs).
    pub(crate) fn capacitive_energy(&self, ccm: bool, e_off: f64) -> f64 {
        (0.5 * self.c_oss * self.v_turn_on(ccm).powi(2) - e_off).max(0.0)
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
        // CCM candidate (module docs, "CCM"): volt-second balance on L_m gives D_eff and ΔI;
        // with leakage the charge balance of the output is a quadratic in I_mid.
        let d_eff = v_r / (k * self.v_in + v_r);
        let d_i = self.v_in * d_eff * t / (l_m + l_lk);
        let i_mid = if l_lk > 0.0 {
            let a_r = l_lk / (2.0 * t * (self.v_clamp - v_r));
            let a_c = l_lk / (2.0 * t * (self.v_in + v_r));
            let qa = a_r + a_c;
            let qb = (1.0 - d_eff) - (a_r - a_c) * d_i;
            let qc = self.i_out / n + qa * d_i * d_i / 4.0;
            let disc = qb * qb - 4.0 * qa * qc;
            if !(disc >= 0.0 && qb > 0.0) {
                return Err(invalid(format!(
                    "no CCM steady state: the leakage reset and the turn-on commutation \
                     take more output charge than the off-time delivers (discriminant \
                     {disc} A²); lower l_lk or i_out, or raise v_clamp"
                )));
            }
            // Smaller root in the cancellation-free form 2c/(b + √disc); it tends to
            // I_out/(n·(1 − D_eff)) for L_lk → 0.
            2.0 * qc / (qb + disc.sqrt())
        } else {
            self.i_out / (n * (1.0 - d_eff))
        };
        let i_valley = i_mid - 0.5 * d_i;
        let ccm = i_valley >= 0.0;
        // (mode, D, D_eff, D_2, I_min, I_pk, t_c)
        let (mode, d, d_eff, d2, i_v, i_pk, t_c) = if ccm {
            let i_pk = i_mid + 0.5 * d_i;
            let t_c = if l_lk > 0.0 {
                l_lk * i_valley / (self.v_in + v_r)
            } else {
                0.0
            };
            let d = d_eff + t_c * f;
            let t_r = if l_lk > 0.0 {
                l_lk * i_pk / (self.v_clamp - v_r)
            } else {
                0.0
            };
            if t_r > (1.0 - d) * t {
                return Err(invalid(format!(
                    "the leakage reset t_r = {t_r} s does not fit into the off-time \
                     (1 − D)·T = {} s: raise v_clamp or lower l_lk",
                    (1.0 - d) * t
                )));
            }
            (
                FlybackMode::Continuous,
                d,
                d_eff,
                1.0 - d_eff,
                i_valley,
                i_pk,
                t_c,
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
            (FlybackMode::Discontinuous, d, d, d2, 0.0, i_pk, 0.0)
        };
        // Trapezoid from a to b over the fraction x of the period: mean (a + b)/2·x,
        // mean square x·(a² + a·b + b²)/3.
        let trap_ms = |a: f64, b: f64, x: f64| x * (a * a + a * b + b * b) / 3.0;
        // Switch: 0 → I_min over t_c (turn-on commutation), I_min → I_pk over D_eff·T.
        let x_c = t_c * f;
        let i_switch_rms = (trap_ms(0.0, i_v, x_c) + trap_ms(i_v, i_pk, d_eff)).sqrt();
        let i_switch_avg = 0.5 * i_v * x_c + 0.5 * (i_v + i_pk) * d_eff;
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
        // Rectifier (secondary, ×n): 0 → n·i_m(t_r) during the reset, then with i_m down to
        // n·I_on = n·(I_min + n·V_out·t_c/L_m) at the switch turn-on, then 0 at the end of
        // the commutation t_c (module docs). DCM: the triangle 0 → n·i_m(t_r) → 0 (I_on = 0).
        let i_m_reset = i_pk - v_r * t_reset / l_m;
        let i_rectifier_peak = n * i_m_reset;
        let i_m_turn_on = if ccm { i_v + v_r * t_c / l_m } else { 0.0 };
        let x_r = t_reset * f;
        let i_rectifier_rms = if ccm {
            trap_ms(0.0, i_rectifier_peak, x_r)
                + trap_ms(i_rectifier_peak, n * i_m_turn_on, d2 - x_r - x_c)
                + trap_ms(n * i_m_turn_on, 0.0, x_c)
        } else {
            trap_ms(i_rectifier_peak, 0.0, d2)
        }
        .sqrt();
        let zero_current_turn_on = l_lk > 0.0 || mode == FlybackMode::Discontinuous;
        let w = FlybackWaveforms {
            mode,
            duty: d,
            d2,
            i_valley: i_v,
            i_peak: i_pk,
            i_m_on_avg: 0.5 * (i_v + i_pk),
            duty_eff: d_eff,
            t_commutation: t_c,
            i_m_turn_on,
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

    /// How the turn-on energy of `switch` fits the rectifier; `None` in DCM (turn-on at zero current). Errors
    /// as [`Self::waveforms`].
    pub fn turn_on_basis(
        &self,
        switch: &MosfetParams,
        rectifier: &DiodeParams,
    ) -> Result<Option<TurnOnBasis>> {
        let w = self.waveforms()?;
        let on = w.mode == FlybackMode::Continuous && is_hard_turn_on(w.i_valley, w.i_peak);
        Ok(on.then(|| switch.turn_on_basis(rectifier.freewheel_kind())))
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
        let ccm = w.mode == FlybackMode::Continuous;
        let kind = rectifier.freewheel_kind();
        let e_on = switch.turn_on_energy(t_j.0, kind)?;
        let e_on_25 = switch.turn_on_energy(T_J_RISE, kind)?;
        let (_, e_off) = switch.switching_energies(t_j.0)?;
        let e = |e_ref: f64, i: f64, v: f64| e_ref * (i / switch.i_ref) * (v / switch.v_ref);
        let (i_on, v_on) = (w.i_valley, self.v_turn_on(ccm));
        let e_off = e(e_off, w.i_switch_off, w.v_switch_off);
        let e_sw = e_off
            + self.turn_on_factor(e_on_25, switch.i_ref, switch.v_ref, i_on)? * e(e_on, i_on, v_on)
            + self.capacitive_energy(ccm, e_off);
        let sw = Losses {
            conduction: switch.r_ds_on_checked(t_j.0)? * w.i_switch_rms.powi(2),
            switching: f * e_sw,
        };
        let rec = if ccm {
            rectifier.recovery_loss(self.n * w.i_m_turn_on, w.v_rectifier_off, f, t_j.1)?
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
