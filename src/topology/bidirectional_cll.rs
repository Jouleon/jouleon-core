//! Bidirectional CLL resonant converter (LLC tank C_s–L_s in series, L_p as magnetizing
//! inductance; A. Hillers, D. Christen, J. Biela, "Design of a Highly Efficient Bidirectional
//! Isolated LLC Resonant Converter", EPE-PEMC 2012, DOI 10.1109/EPEPEMC.2012.6397282),
//! simulation mode 1 (first-harmonic approximation, an approximation: model, assumptions and
//! limits in [`super::resonant`]).
//!
//! Circuit: primary full bridge on V_1 (`v_in`, the DC link V_dc of the paper), C_s–L_s,
//! transformer with the turns ratio n = N_p/N_s and the magnetizing (parallel) inductance L_p
//! referred to the primary, secondary full bridge on V_2 (`v_out`, the battery V_bat) with
//! synchronous rectification. Both DC voltages are fixed; the switching frequency sets the
//! transferred power. [`PowerDirection::Forward`] charges the battery (primary bridge drives),
//! [`PowerDirection::Reverse`] discharges it into the DC link (secondary bridge drives). In
//! reverse L_p sits directly across the driving bridge and the gain M_rev = V_1/(n·V_2) cannot
//! exceed 1 (Hillers et al. 2012, eq. 6); their clamped reverse modulation for M_rev > 1
//! (eqs. 8–20) is not modelled.
//!
//! The series resonance is f_r = 1/(2π·√(L_s·C_s)) (Hillers et al. 2012, eq. 1 with
//! k = f_sw/f_r, h = L_p/L_s and Q = √(L_s/C_s)/R_ac).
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

/// Operating point of the bidirectional CLL resonant converter (SI units).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BidirectionalCllOperatingPoint {
    /// Primary DC voltage (DC link) V_1 in V (finite, > 0).
    pub v_in: f64,
    /// Secondary (battery) DC voltage V_2 in V (finite, > 0).
    pub v_out: f64,
    /// Transformer turns ratio N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Series resonant capacitance C_s in F, primary side (finite, > 0).
    pub c_s: f64,
    /// Series resonant inductance L_s in H, primary side (finite, > 0).
    pub l_s: f64,
    /// Parallel (magnetizing) inductance L_p referred to the primary in H
    /// (finite, > 0).
    pub l_p: f64,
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

impl BidirectionalCllOperatingPoint {
    /// Checks that every field is finite and > 0, `c_oss` and `t_dead` finite and ≥ 0,
    /// `t_dead` < 1/(2·f_sw)
    /// ([`crate::Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        for (name, x, unit) in [
            ("v_in", self.v_in, "V"),
            ("v_out", self.v_out, "V"),
            ("n", self.n, ""),
            ("c_s", self.c_s, "F"),
            ("l_s", self.l_s, "H"),
            ("l_p", self.l_p, "H"),
            ("f_sw", self.f_sw, "Hz"),
        ] {
            check_positive("bidirectional CLL", name, x, unit)?;
        }
        ZvsTransition::from_parts("bidirectional CLL", self.c_oss, self.t_dead)?;
        // The back-swing of the ZVS model needs the dead time inside one half period; a dead
        // time of T/2 or more is no valid gate pattern either (review v2.11.0).
        if self.t_dead >= 0.5 / self.f_sw {
            return Err(crate::Error::InvalidParameter(format!(
                "bidirectional CLL: t_dead = {} s must be below half the switching period ({} s)",
                self.t_dead,
                0.5 / self.f_sw
            )));
        }
        Ok(())
    }

    /// Series resonant frequency f_r = 1/(2π·√(L_s·C_s)) in Hz (Hillers et al. 2012).
    pub fn f_r(&self) -> f64 {
        resonant_frequency(self.l_s, self.c_s)
    }

    /// The FHA model of this operating point.
    pub(crate) fn tank(&self) -> Result<Tank> {
        self.validate()?;
        Ok(Tank {
            name: "bidirectional CLL",
            v_1: self.v_in,
            v_2: self.v_out,
            n: self.n,
            l_1: self.l_s,
            c_1: self.c_s,
            tank_2: None,
            l_m: self.l_p,
            f_sw: self.f_sw,
            direction: self.direction,
            zvs: ZvsTransition::from_parts("bidirectional CLL", self.c_oss, self.t_dead)?,
        })
    }

    /// First-harmonic operating point ([`super::resonant`] module docs; for this tank the
    /// gain is eq. 3 (forward) and eq. 6 (reverse) of Hillers et al. 2012).
    ///
    /// # Errors
    ///
    /// [`crate::Error::InvalidParameter`] for an invalid operating point or when the FHA has
    /// no operating point (the voltage gain is not reachable at f_sw, e.g. f_sw = f_r with
    /// M ≠ 1); [`crate::Error::Unsupported`] in reverse with M_rev = V_1/(n·V_2) ≥ 1, which
    /// needs the clamped modulation of Hillers et al. 2012 (eqs. 8–20, not implemented).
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
    /// power is transferred at this f_sw; [`crate::Error::NoConvergence`] without a steady state;
    /// [`crate::Error::Unsupported`] in reverse with V_1/(n·V_2) ≥ 1 (see [`Self::fha`]).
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

    /// Hillers et al. 2012 tank at 450 V → 30 V, 150 kHz.
    fn op() -> BidirectionalCllOperatingPoint {
        BidirectionalCllOperatingPoint {
            v_in: 450.0,
            v_out: 30.0,
            n: 12.5,
            c_s: 7.5e-9,
            l_s: 172e-6,
            l_p: 172e-6,
            f_sw: 150e3,
            direction: PowerDirection::Forward,
            c_oss: 0.0,
            t_dead: 0.0,
        }
    }

    #[test]
    fn invalid_fields_are_errors() {
        for k in 0..7 {
            let mut o = op();
            let f = [
                &mut o.v_in,
                &mut o.v_out,
                &mut o.n,
                &mut o.c_s,
                &mut o.l_s,
                &mut o.l_p,
                &mut o.f_sw,
            ];
            *f[k] = f64::NAN;
            assert!(matches!(o.fha(), Err(Error::InvalidParameter(_))), "{k}");
        }
    }

    #[test]
    fn reverse_gain_above_one_has_no_fha_point() {
        // M_rev = 450/(12.5·30) = 1.2 > 1: eq. 6 never exceeds 1. Since v2.11.0 (plan §1.3)
        // this is `Unsupported` (the clamped modulation is not implemented), not the generic
        // `InvalidParameter`.
        let o = BidirectionalCllOperatingPoint {
            direction: PowerDirection::Reverse,
            ..op()
        };
        assert!(matches!(o.fha(), Err(Error::Unsupported(_))));
    }

    #[test]
    fn at_resonance_the_gain_is_one_for_every_load() {
        // f_sw = f_r: |H| = 1 for every R, so M = 0.8333 has no FHA operating point.
        let o = BidirectionalCllOperatingPoint {
            f_sw: op().f_r(),
            ..op()
        };
        assert!(matches!(o.fha(), Err(Error::InvalidParameter(_))));
    }
}
