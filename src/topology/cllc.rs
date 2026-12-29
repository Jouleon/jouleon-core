//! Symmetric bidirectional CLLC resonant converter, simulation mode 1 (first-harmonic
//! approximation, an approximation: model, assumptions and limits in [`super::resonant`]).
//!
//! Circuit: primary full bridge on V_1, C_r1–L_r1, transformer (turns ratio n = N_p/N_s,
//! magnetizing inductance L_m referred to the primary), L_r2–C_r2 on the secondary side,
//! secondary full bridge on V_2. Both DC voltages are fixed; the switching frequency sets the
//! transferred power (frequency control). In [`PowerDirection::Forward`] the primary bridge
//! drives and the secondary bridge rectifies synchronously, in [`PowerDirection::Reverse`] the
//! other way round.
//!
//! Referred to the primary the tank is the T network C_r1–L_r1, L_m, n²·L_r2–C_r2/n²; the
//! series resonances are f_r1 = 1/(2π·√(L_r1·C_r1)) and f_r2 = 1/(2π·√(L_r2·C_r2)) (equal for a
//! symmetric tank, n²·L_r2 = L_r1 and C_r2/n² = C_r1).
//!
//! **Switch positions** ([`RESONANT_SWITCHES`](super::RESONANT_SWITCHES), the order of the study's part roles): 0…3 the
//! primary bridge (leg a upper, a lower, b upper, b lower), 4…7 the secondary bridge (leg c
//! upper, c lower, d upper, d lower).

use serde::{Deserialize, Serialize};

use super::resonant::{
    check_positive, resonant_frequency, PowerDirection, ResonantFha, ResonantLosses,
    ResonantSharedHeatsinkResult, ResonantThermalResult, Tank, ZvsTransition,
};
use super::resonant_exact::{
    ResonantExactLosses, ResonantExactSharedHeatsinkResult, ResonantExactThermalResult,
    ResonantSteadyState,
};
use crate::coupling::FixedPointOptions;
use crate::losses::MosfetParams;
use crate::thermal::SharedHeatsink;
use crate::Result;

/// Operating point of the CLLC resonant converter (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CllcOperatingPoint {
    /// Primary DC voltage V_1 in V (finite, > 0).
    pub v_in: f64,
    /// Secondary DC voltage V_2 in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Primary resonant inductance L_r1 in H (finite, > 0).
    pub l_r1: f64,
    /// Primary resonant capacitance C_r1 in F (finite, > 0).
    pub c_r1: f64,
    /// Secondary resonant inductance L_r2 in H, on the secondary side (not referred;
    /// finite, > 0).
    pub l_r2: f64,
    /// Secondary resonant capacitance C_r2 in F, on the secondary side (not referred;
    /// finite, > 0).
    pub c_r2: f64,
    /// Magnetizing inductance referred to the primary in H (finite, > 0).
    pub l_m: f64,
    /// Switching frequency in Hz (finite, > 0); with both DC sides fixed it sets the
    /// transferred power (frequency control).
    pub f_sw: f64,
    /// Power flow direction (default forward, V_1 → V_2; omitted in the project file then).
    #[serde(default, skip_serializing_if = "PowerDirection::is_forward")]
    pub direction: PowerDirection,
    /// Charge-equivalent output capacitance C_oss per switch of the driving bridge in F
    /// (finite, ≥ 0; C_oss = Q_oss/V at the bridge voltage). With `t_dead` > 0 it sets the
    /// ZVS transition and the capacitive turn-on loss C_oss·V_r² ([`super::resonant`] module
    /// docs, "ZVS transition"); 0 (default, omitted in the project file): ZVS turn-on is
    /// loss-free.
    #[serde(default, skip_serializing_if = "super::resonant::is_zero")]
    pub c_oss: f64,
    /// Dead time of the bridges in s (finite, ≥ 0); 0 (default, omitted in the project
    /// file): no ZVS transition model.
    #[serde(default, skip_serializing_if = "super::resonant::is_zero")]
    pub t_dead: f64,
}

impl CllcOperatingPoint {
    /// Checks that every field is finite and > 0, `c_oss` and `t_dead` finite and ≥ 0,
    /// `t_dead` < 1/(2·f_sw)
    /// ([`crate::Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        for (name, x, unit) in [
            ("v_in", self.v_in, "V"),
            ("v_out", self.v_out, "V"),
            ("n", self.n, ""),
            ("l_r1", self.l_r1, "H"),
            ("c_r1", self.c_r1, "F"),
            ("l_r2", self.l_r2, "H"),
            ("c_r2", self.c_r2, "F"),
            ("l_m", self.l_m, "H"),
            ("f_sw", self.f_sw, "Hz"),
        ] {
            check_positive("CLLC", name, x, unit)?;
        }
        ZvsTransition::from_parts("CLLC", self.c_oss, self.t_dead)?;
        // The back-swing of the ZVS model needs the dead time inside one half period; a dead
        // time of T/2 or more is no valid gate pattern either (review v2.11.0).
        if self.t_dead >= 0.5 / self.f_sw {
            return Err(crate::Error::InvalidParameter(format!(
                "CLLC: t_dead = {} s must be below half the switching period ({} s)",
                self.t_dead,
                0.5 / self.f_sw
            )));
        }
        Ok(())
    }

    /// Primary series resonant frequency f_r1 = 1/(2π·√(L_r1·C_r1)) in Hz.
    pub fn f_r1(&self) -> f64 {
        resonant_frequency(self.l_r1, self.c_r1)
    }

    /// Secondary series resonant frequency f_r2 = 1/(2π·√(L_r2·C_r2)) in Hz.
    pub fn f_r2(&self) -> f64 {
        resonant_frequency(self.l_r2, self.c_r2)
    }

    /// The FHA model of this operating point.
    pub(crate) fn tank(&self) -> Result<Tank> {
        self.validate()?;
        Ok(Tank {
            name: "CLLC",
            v_1: self.v_in,
            v_2: self.v_out,
            n: self.n,
            l_1: self.l_r1,
            c_1: self.c_r1,
            tank_2: Some((self.l_r2, self.c_r2)),
            l_m: self.l_m,
            f_sw: self.f_sw,
            direction: self.direction,
            zvs: ZvsTransition::from_parts("CLLC", self.c_oss, self.t_dead)?,
        })
    }

    /// First-harmonic operating point ([`super::resonant`] module docs).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for an invalid operating point or when the FHA has
    /// no operating point (the voltage gain is not reachable at f_sw).
    pub fn fha(&self) -> Result<ResonantFha> {
        self.tank()?.fha()
    }

    /// Transferred power in W at port 2 (FHA), signed: > 0 forward, < 0 reverse.
    ///
    /// # Errors
    ///
    /// Those of [`Self::fha`].
    pub fn p_out(&self) -> Result<f64> {
        Ok(self.fha()?.p_out)
    }

    /// Exact periodic steady state ([`super::resonant_exact`]) with the resistance of the current path
    /// through each bridge in Ω (finite, ≥ 0; two switches in series, 2·R_DS(on)): `r_primary`, and
    /// `r_secondary` on the secondary side.
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for an invalid operating point or resistance, or when no
    /// power is transferred at this f_sw; [`crate::Error::NoConvergence`] without a steady state.
    pub fn steady_state(&self, r_primary: f64, r_secondary: f64) -> Result<ResonantSteadyState> {
        Ok(self.tank()?.exact(r_primary, r_secondary)?.0)
    }

    /// Mode-1 losses of the [`RESONANT_SWITCHES`](super::RESONANT_SWITCHES) switches (`switches` in
    /// position order) at junction temperatures `t_j` (°C, one per switch) from the exact steady state
    /// with their on-resistances ([`super::resonant_exact`]).
    ///
    /// # Errors
    ///
    /// Those of [`Self::steady_state`] and of the arguments as for [`Self::losses`].
    pub fn exact_losses(
        &self,
        switches: &[MosfetParams],
        t_j: &[f64],
    ) -> Result<ResonantExactLosses> {
        self.tank()?.exact_losses(switches, t_j)
    }

    /// [`Self::exact_losses`] with each switch on its own thermal path `r_th_ja` (K/W, finite and > 0)
    /// to ambient `t_ambient` (°C), solved with `options`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::exact_losses`] and of the fixed point ([`crate::Error::ThermalRunaway`],
    /// [`crate::Error::NoConvergence`]).
    pub fn exact_losses_coupled(
        &self,
        switches: &[MosfetParams],
        r_th_ja: &[f64],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantExactThermalResult> {
        self.tank()?
            .exact_losses_coupled(switches, r_th_ja, t_ambient, options)
    }

    /// [`Self::exact_losses`] with all switches on one shared heat sink (device k = switch position k),
    /// from ambient `t_ambient` (°C) with `options`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::exact_losses_coupled`], and a heat sink with another device count.
    pub fn exact_losses_coupled_shared_heatsink(
        &self,
        switches: &[MosfetParams],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantExactSharedHeatsinkResult> {
        self.tank()?
            .exact_losses_coupled_shared_heatsink(switches, heatsink, t_ambient, options)
    }

    /// FHA losses (an estimate, [`Self::exact_losses`] is the better model) of the [`RESONANT_SWITCHES`](super::RESONANT_SWITCHES) switches (`switches` in position order) at
    /// junction temperatures `t_j` (°C, one per switch): conduction I_rms²·R_DS(on)(T_j),
    /// switching of the driving bridge at the FHA tank current of the switching instants
    /// (module docs of [`super::resonant`]).
    ///
    /// # Errors
    ///
    /// Those of [`Self::fha`]; [`crate::Error::InvalidParameter`] for a slice length other
    /// than [`RESONANT_SWITCHES`](super::RESONANT_SWITCHES), invalid MOSFET parameters, a junction temperature that is
    /// not finite or not above −273.15 °C or a negative R_DS(on) there.
    pub fn losses(&self, switches: &[MosfetParams], t_j: &[f64]) -> Result<ResonantLosses> {
        self.tank()?.losses(switches, t_j)
    }

    /// Losses and junction temperatures with each switch on its own thermal path `r_th_ja`
    /// (K/W, finite and > 0, one per switch) to ambient `t_ambient` (°C), solved by
    /// [`crate::coupling::solve_network_coupled`] with `options`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::losses`] and of the fixed point ([`crate::Error::ThermalRunaway`],
    /// [`crate::Error::NoConvergence`]).
    pub fn losses_coupled(
        &self,
        switches: &[MosfetParams],
        r_th_ja: &[f64],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantThermalResult> {
        self.tank()?
            .losses_coupled(switches, r_th_ja, t_ambient, options)
    }

    /// Losses and temperatures with all switches on one shared heat sink of
    /// [`RESONANT_SWITCHES`](super::RESONANT_SWITCHES) devices (device k = switch position k), from ambient `t_ambient`
    /// (°C) with `options`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::losses_coupled`], and a heat sink with another device count.
    pub fn losses_coupled_shared_heatsink(
        &self,
        switches: &[MosfetParams],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<ResonantSharedHeatsinkResult> {
        self.tank()?
            .losses_coupled_shared_heatsink(switches, heatsink, t_ambient, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    fn op() -> CllcOperatingPoint {
        CllcOperatingPoint {
            v_in: 400.0,
            v_out: 380.0,
            n: 1.0,
            l_r1: 30e-6,
            c_r1: 37.5e-9,
            l_r2: 30e-6,
            c_r2: 37.5e-9,
            l_m: 150e-6,
            f_sw: 162e3,
            direction: PowerDirection::Forward,
            c_oss: 0.0,
            t_dead: 0.0,
        }
    }

    #[test]
    fn invalid_fields_are_errors() {
        for k in 0..9 {
            let mut o = op();
            let f = [
                &mut o.v_in,
                &mut o.v_out,
                &mut o.n,
                &mut o.l_r1,
                &mut o.c_r1,
                &mut o.l_r2,
                &mut o.c_r2,
                &mut o.l_m,
                &mut o.f_sw,
            ];
            *f[k] = 0.0;
            assert!(matches!(o.fha(), Err(Error::InvalidParameter(_))), "{k}");
        }
    }

    #[test]
    fn gain_above_the_no_load_gain_has_no_fha_point() {
        // Far above resonance the no-load gain |Z_m/(Z_1 + Z_m)| is below 1.
        let o = CllcOperatingPoint {
            v_out: 400.0,
            f_sw: 400e3,
            ..op()
        };
        assert!(matches!(o.fha(), Err(Error::InvalidParameter(_))));
    }
}
