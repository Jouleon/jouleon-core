//! Three-phase two-level voltage-source inverter (B6 bridge) with sinusoidal PWM, IGBT and
//! antiparallel freewheeling diode per switch (simulation mode 1).
//!
//! # Model
//!
//! One phase leg with DC-link voltage V_dc, modulation index m (sine PWM without third-harmonic
//! injection, linear range 0 ≤ m ≤ 1), sinusoidal phase current i(θ) = Î·sin(θ − φ) and
//! power factor cos φ of the fundamental. The local (switching-period) duty cycle of the upper
//! switch is
//!
//! ```text
//! d(θ) = (1 + m·sin θ) / 2
//! ```
//!
//! For i > 0 the upper IGBT conducts during d and the lower diode during 1 − d; for i < 0 the
//! lower IGBT and the upper diode are the mirror image. Averaging the local values over one
//! fundamental period (f_sw ≫ f_out) gives the device currents (Graovac, Pürschel: *IGBT Power
//! Losses Calculation Using the Data-Sheet Parameters*, Infineon application note v1.1, 2009,
//! section 4; Wintrich, Nicolai, Tursky, Reimann: *Application Manual Power Semiconductors*,
//! 2nd ed., SEMIKRON, 2015, section 3.3):
//!
//! ```text
//! I_avg,T = Î·(1/(2π) + m·cos φ/8)      I_rms,T² = Î²·(1/8 + m·cos φ/(3π))
//! I_avg,D = Î·(1/(2π) − m·cos φ/8)      I_rms,D² = Î²·(1/8 − m·cos φ/(3π))
//! ```
//!
//! Derivation: with u = θ − φ, (1/2π)·∫₀^π sin(u + φ)·sin u du = cos φ/4 and
//! (1/2π)·∫₀^π sin(u + φ)·sin² u du = 2·cos φ/(3π); the φ-odd parts integrate to zero, so the
//! result depends only on cos φ and holds for −1 ≤ cos φ ≤ 1 (motor and generator operation).
//! The conduction losses are then `P = V_0(T_j)·I_avg + r(T_j)·I_rms²` of
//! [`IgbtParams::conduction_loss`] / [`DiodeParams::conduction_loss`].
//!
//! # Switching
//!
//! Each IGBT and diode switches in every switching period of the half wave in which its leg
//! current flows in its direction, at the instantaneous current Î·|sin u| and the blocking
//! voltage V_dc. With the energy law of [`crate::losses::EnergyScaling`],
//! E ∝ (I/I_ref)^K_i, the period average is
//!
//! ```text
//! P_sw = f_sw · E(Î, V_dc, T_j) · k(K_i),
//! k(K_i) = (1/2π)·∫₀^π sin^K_i u du = Γ((K_i + 1)/2) / (2·√π·Γ(K_i/2 + 1))
//! ```
//!
//! (module documentation of [`crate::losses::igbt`]; Wallis/beta integral, Abramowitz & Stegun
//! 6.2.1, 6.2.2). For K_i = 1 this is the familiar mean switched current Î/π of Graovac/Pürschel,
//! section 4. For K_i = 0 it gives E_ref·f_sw/2 (current-independent energy, half the switching
//! events). K_i = 0 is a degenerate fit: the switching loss then does not vanish as Î → 0
//! (it stays f_sw·E(V_dc, T_j)/2, e.g. f_sw·(E_on + E_off)/2 for the IGBT), so use it only
//! where the energy really is current-independent. The turn-on loss of the diode is neglected (Graovac/Pürschel, section 3).
//!
//! # Assumptions and validity
//!
//! f_sw ≫ f_out, sinusoidal phase current without ripple, dead time and minimum pulse widths
//! neglected, linear on-state characteristics, all three legs symmetric (each of the six
//! IGBTs and six diodes has the same loss at the same junction temperature), hard switching
//! with an inductive load.

use serde::{Deserialize, Serialize};

use crate::coupling::FixedPointOptions;
use crate::losses::{DiodeParams, IgbtParams, Losses};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures};
use crate::{Error, Result};

/// Number of IGBTs (and of diodes) in a B6 bridge.
pub const B6_SWITCHES: usize = 6;

/// Operating point of a B6 inverter with sinusoidal PWM (see the module documentation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B6OperatingPoint {
    /// DC-link voltage V_dc in V (blocking voltage at every switching event). Range: > 0.
    pub v_dc: f64,
    /// Peak (amplitude) of the sinusoidal phase current Î in A. Range: ≥ 0.
    pub i_peak: f64,
    /// Modulation index m, dimensionless: phase-voltage amplitude = m·V_dc/2. Sine PWM without
    /// third harmonic, linear range 0 ≤ m ≤ 1.
    pub m: f64,
    /// Power factor cos φ of the fundamental, dimensionless. Range: −1 ≤ cos φ ≤ 1
    /// (negative for generator / regenerative operation).
    pub cos_phi: f64,
    /// Switching frequency f_sw in Hz. Range: ≥ 0 (must be ≫ output frequency for the model).
    pub f_sw: f64,
}

/// Losses of one IGBT and one diode of a B6 inverter, in W. By symmetry all six IGBTs (and all
/// six diodes) have these losses when they are at the same junction temperature.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct B6Losses {
    /// Conduction and switching (turn-on + turn-off) loss of one IGBT in W.
    pub igbt: Losses,
    /// Conduction and reverse-recovery loss of one diode in W (recovery as `switching`).
    pub diode: Losses,
}

impl B6Losses {
    /// Total loss of the bridge in W: `6·(P_IGBT + P_diode)`.
    pub fn total(&self) -> f64 {
        B6_SWITCHES as f64 * (self.igbt.total() + self.diode.total())
    }
}

/// Half-wave factor of the switching loss for a sinusoidal current,
/// `k(K_i) = (1/2π)·∫₀^π sin^K_i θ dθ = Γ((K_i + 1)/2) / (2·√π·Γ(K_i/2 + 1))`, dimensionless.
///
/// `k_i` is the current exponent K_i of [`crate::losses::EnergyScaling`], range 0 ≤ K_i ≤ 100.
/// k(0) = 1/2, k(1) = 1/π, k(2) = 1/4. Source: Wallis/beta integral (Abramowitz & Stegun
/// 6.2.1, 6.2.2); Γ via the Lanczos approximation (g = 7, 9 terms; relative error of ln Γ about
/// 1e-15, so the result is accurate to about 1e-14 for K_i ≤ 10).
pub fn sine_half_wave_factor(k_i: f64) -> Result<f64> {
    if !(k_i.is_finite() && (0.0..=100.0).contains(&k_i)) {
        return Err(Error::InvalidParameter(format!(
            "k_i must be finite and in [0, 100], got {k_i}"
        )));
    }
    let k = (ln_gamma((k_i + 1.0) / 2.0) - ln_gamma(k_i / 2.0 + 1.0)).exp()
        / (2.0 * std::f64::consts::PI.sqrt());
    if k.is_finite() && k > 0.0 {
        Ok(k)
    } else {
        Err(Error::InvalidParameter(format!(
            "half-wave factor not finite for k_i = {k_i}"
        )))
    }
}

/// ln Γ(x) for x ≥ 0.5 (Lanczos approximation, C. Lanczos, "A precision approximation of the
/// gamma function", SIAM J. Numer. Anal. Ser. B 1 (1964) 86–96; coefficient set g = 7, n = 9
/// by P. Godfrey, "A note on the computation of the convergent Lanczos complex Gamma
/// approximation", 2001).
fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let mut a = P[0];
    for (i, p) in P.iter().enumerate().skip(1) {
        a += p / (x + i as f64);
    }
    let t = x + G + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

impl B6OperatingPoint {
    /// Checks the ranges stated on the fields.
    pub fn validate(&self) -> Result<()> {
        let bad = |name: &str, v: f64, range: &str| {
            Err(Error::InvalidParameter(format!(
                "{name} must be finite and {range}, got {v}"
            )))
        };
        if !(self.v_dc.is_finite() && self.v_dc > 0.0) {
            return bad("v_dc", self.v_dc, "> 0 V");
        }
        if !(self.i_peak.is_finite() && self.i_peak >= 0.0) {
            return bad("i_peak", self.i_peak, "≥ 0 A");
        }
        if !(self.m.is_finite() && (0.0..=1.0).contains(&self.m)) {
            return bad("m", self.m, "in [0, 1] (sine PWM, linear range)");
        }
        if !(self.cos_phi.is_finite() && (-1.0..=1.0).contains(&self.cos_phi)) {
            return bad("cos_phi", self.cos_phi, "in [-1, 1]");
        }
        if !(self.f_sw.is_finite() && self.f_sw >= 0.0) {
            return bad("f_sw", self.f_sw, "≥ 0 Hz");
        }
        Ok(())
    }

    /// Signed AC output power of the three phases in W:
    ///
    /// ```text
    /// P_out = 3/2 · V̂_ph · Î · cos φ,   V̂_ph = m · V_dc / 2
    /// ```
    ///
    /// V̂_ph is the amplitude of the fundamental phase voltage (to the DC-link midpoint) of
    /// sine PWM in the linear range (Mohan, Undeland, Robbins, *Power Electronics*, 3rd ed.,
    /// ch. 8, sinusoidal PWM: fundamental of one leg `m_a · V_d / 2` for m_a ≤ 1; the same
    /// relation is the `d(θ)` of the module docs); the power of a balanced three-phase system is
    /// `3 · (V̂/√2) · (Î/√2) · cos φ`. Only the fundamental carries active power because the
    /// phase current is assumed sinusoidal.
    ///
    /// Sign: `P_out > 0` for motor operation (cos φ > 0, power flows from the DC link to the
    /// AC side), `P_out < 0` for generator operation (cos φ < 0, the AC side is the input).
    /// [`super::efficiency`] takes this signed value.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]) or a
    /// non-finite product (overflow).
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        let v_ph = self.m * self.v_dc / 2.0;
        super::finite_power("B6 p_out", 1.5 * v_ph * self.i_peak * self.cos_phi)
    }

    /// Average and RMS current of one IGBT in A, `(I_avg,T, I_rms,T)`:
    /// `I_avg = Î·(1/(2π) + m·cos φ/8)`, `I_rms² = Î²·(1/8 + m·cos φ/(3π))` (module docs).
    pub fn igbt_currents(&self) -> Result<(f64, f64)> {
        self.validate()?;
        Ok(self.currents(1.0))
    }

    /// Average and RMS current of one diode in A, `(I_avg,D, I_rms,D)`:
    /// `I_avg = Î·(1/(2π) − m·cos φ/8)`, `I_rms² = Î²·(1/8 − m·cos φ/(3π))` (module docs).
    pub fn diode_currents(&self) -> Result<(f64, f64)> {
        self.validate()?;
        Ok(self.currents(-1.0))
    }

    /// `sign = +1` IGBT, `−1` diode. Both brackets are > 0 for |m·cos φ| ≤ 1
    /// (1/(2π) > 1/8 and 1/8 > 1/(3π)), so no negative values reach the square root.
    fn currents(&self, sign: f64) -> (f64, f64) {
        use std::f64::consts::PI;
        let mc = sign * self.m * self.cos_phi;
        let i = self.i_peak;
        let i_avg = i * (1.0 / (2.0 * PI) + mc / 8.0);
        let i_rms = i * (1.0 / 8.0 + mc / (3.0 * PI)).sqrt();
        (i_avg, i_rms)
    }

    /// Losses of one IGBT in W at junction temperature `t_j` in °C.
    pub fn igbt_losses(&self, igbt: &IgbtParams, t_j: f64) -> Result<Losses> {
        let (i_avg, i_rms) = self.igbt_currents()?;
        let k = sine_half_wave_factor(igbt.e_scaling.k_i)?;
        Ok(Losses {
            conduction: igbt.conduction_loss(i_avg, i_rms, t_j)?,
            switching: finite(
                "igbt switching loss",
                igbt.switching_loss(self.i_peak, self.v_dc, self.f_sw, t_j)? * k,
            )?,
        })
    }

    /// Losses of one diode in W at junction temperature `t_j` in °C (reverse recovery as
    /// [`Losses::switching`]).
    pub fn diode_losses(&self, diode: &DiodeParams, t_j: f64) -> Result<Losses> {
        let (i_avg, i_rms) = self.diode_currents()?;
        let k = sine_half_wave_factor(diode.e_scaling.k_i)?;
        Ok(Losses {
            conduction: diode.conduction_loss(i_avg, i_rms, t_j)?,
            switching: finite(
                "diode recovery loss",
                diode.recovery_loss(self.i_peak, self.v_dc, self.f_sw, t_j)? * k,
            )?,
        })
    }

    /// Losses of one IGBT (at `t_j_igbt` in °C) and one diode (at `t_j_diode` in °C) in W.
    /// The bridge total is [`B6Losses::total`].
    pub fn losses(
        &self,
        igbt: &IgbtParams,
        diode: &DiodeParams,
        t_j_igbt: f64,
        t_j_diode: f64,
    ) -> Result<B6Losses> {
        Ok(B6Losses {
            igbt: self.igbt_losses(igbt, t_j_igbt)?,
            diode: self.diode_losses(diode, t_j_diode)?,
        })
    }

    /// Losses and junction temperatures with electro-thermal coupling on a shared heat sink.
    ///
    /// `heatsink` must hold exactly 12 devices in this order: index `2·l + s` is the IGBT and
    /// `6 + 2·l + s` the diode of leg `l` (0, 1, 2 = phases a, b, c) and side `s` (0 = upper,
    /// 1 = lower). Each device's loss is evaluated at its own junction temperature; the steady
    /// state `T_j = T_a + Z·P(T_j)` is solved by [`SharedHeatsink::solve_coupled`] from ambient
    /// temperature `t_ambient` in °C with `options`. Thermal runaway gives
    /// [`Error::ThermalRunaway`].
    pub fn losses_coupled(
        &self,
        igbt: &IgbtParams,
        diode: &DiodeParams,
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<B6ThermalResult> {
        self.validate()?;
        let n = 2 * B6_SWITCHES;
        if heatsink.devices.len() != n {
            return Err(Error::InvalidParameter(format!(
                "B6 heat sink needs {n} devices (6 IGBTs, then 6 diodes), got {}",
                heatsink.devices.len()
            )));
        }
        let device_losses = |t_j: &[f64]| -> Result<Vec<Losses>> {
            let mut out = Vec::with_capacity(n);
            for &t in &t_j[..B6_SWITCHES] {
                out.push(self.igbt_losses(igbt, t)?);
            }
            for &t in &t_j[B6_SWITCHES..] {
                out.push(self.diode_losses(diode, t)?);
            }
            Ok(out)
        };
        let (temperatures, res) = heatsink.solve_coupled(
            |t_j| Ok(device_losses(t_j)?.iter().map(Losses::total).collect()),
            t_ambient,
            options,
        )?;
        let devices = device_losses(&res.t_j)?;
        Ok(B6ThermalResult {
            devices,
            temperatures,
            iterations: res.iterations,
        })
    }
}

fn finite(name: &str, x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::InvalidParameter(format!("{name} is not finite")))
    }
}

/// Result of [`B6OperatingPoint::losses_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct B6ThermalResult {
    /// Loss of each of the 12 devices in W, evaluated at the junction temperatures in
    /// `temperatures.t_j` (order as in [`B6OperatingPoint::losses_coupled`]).
    pub devices: Vec<Losses>,
    /// Junction, case and heat-sink temperatures in °C at the steady state.
    pub temperatures: SharedHeatsinkTemperatures,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

impl B6ThermalResult {
    /// Total loss of the bridge in W (sum over the 12 devices).
    pub fn total(&self) -> f64 {
        self.devices.iter().map(Losses::total).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::EnergyScaling;
    use std::f64::consts::PI;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    fn op(m: f64, cos_phi: f64) -> B6OperatingPoint {
        B6OperatingPoint {
            v_dc: 600.0,
            i_peak: 100.0,
            m,
            cos_phi,
            f_sw: 10e3,
        }
    }

    /// Generic example IGBT (`example-igbt`), not a real part.
    fn igbt() -> IgbtParams {
        IgbtParams {
            t_j_ref: 125.0,
            v_ce0_ref: 0.8,
            v_ce0_tc: 0.0,
            r_ce_ref: 0.008,
            r_ce_tc: 0.0,
            e_on_ref: 6e-3,
            e_off_ref: 8e-3,
            e_scaling: EnergyScaling::linear(150.0, 600.0, 125.0),
        }
    }

    /// Generic example diode (`example-diode`), not a real part.
    fn diode() -> DiodeParams {
        DiodeParams {
            t_j_ref: 125.0,
            v_f0_ref: 0.9,
            v_f0_tc: 0.0,
            r_f_ref: 0.006,
            r_f_tc: 0.0,
            e_rec_ref: 4e-3,
            recovery: None,
            e_scaling: EnergyScaling::linear(150.0, 600.0, 125.0),
        }
    }

    #[test]
    fn half_wave_factor_closed_forms() {
        // (1/2π)∫₀^π sin^n: n = 0 → 1/2, 1 → 1/π, 2 → 1/4, 3 → (4/3)/(2π) = 2/(3π).
        assert!(close(sine_half_wave_factor(0.0).unwrap(), 0.5, 1e-14));
        assert!(close(sine_half_wave_factor(1.0).unwrap(), 1.0 / PI, 1e-14));
        assert!(close(sine_half_wave_factor(2.0).unwrap(), 0.25, 1e-14));
        assert!(close(
            sine_half_wave_factor(3.0).unwrap(),
            2.0 / (3.0 * PI),
            1e-14
        ));
        assert!(sine_half_wave_factor(-0.1).is_err());
        assert!(sine_half_wave_factor(f64::NAN).is_err());
    }

    #[test]
    fn current_split_conserves_phase_current() {
        // Per leg half wave: IGBT + diode carry the whole positive half wave, so
        // I_avg,T + I_avg,D = Î/π and I_rms,T² + I_rms,D² = Î²/4.
        let o = op(0.9, 0.85);
        let (at, rt) = o.igbt_currents().unwrap();
        let (ad, rd) = o.diode_currents().unwrap();
        assert!(close(at + ad, 100.0 / PI, 1e-14));
        assert!(close(rt * rt + rd * rd, 1e4 / 4.0, 1e-14));
    }

    #[test]
    fn zero_modulation_gives_equal_igbt_and_diode_currents() {
        let o = op(0.0, 0.85);
        assert_eq!(o.igbt_currents().unwrap(), o.diode_currents().unwrap());
    }

    #[test]
    fn generator_mode_mirrors_igbt_and_diode() {
        let (a, b) = (op(0.9, 0.6), op(0.9, -0.6));
        assert_eq!(a.igbt_currents().unwrap(), b.diode_currents().unwrap());
        assert_eq!(a.diode_currents().unwrap(), b.igbt_currents().unwrap());
    }

    #[test]
    fn zero_current_has_zero_loss_for_linear_energy() {
        let mut o = op(0.9, 0.85);
        o.i_peak = 0.0;
        let l = o.losses(&igbt(), &diode(), 125.0, 125.0).unwrap();
        assert_eq!(l.total(), 0.0);
    }

    #[test]
    fn rejects_invalid_operating_points() {
        for o in [
            B6OperatingPoint {
                v_dc: 0.0,
                ..op(0.9, 0.85)
            },
            B6OperatingPoint {
                i_peak: -1.0,
                ..op(0.9, 0.85)
            },
            B6OperatingPoint {
                f_sw: f64::NAN,
                ..op(0.9, 0.85)
            },
            op(1.1, 0.85),
            op(-0.1, 0.85),
            op(0.9, 1.01),
            op(0.9, f64::INFINITY),
        ] {
            assert!(o.losses(&igbt(), &diode(), 125.0, 125.0).is_err(), "{o:?}");
        }
        let o = op(0.9, 0.85);
        assert!(o.losses(&igbt(), &diode(), f64::NAN, 125.0).is_err());
    }
}
