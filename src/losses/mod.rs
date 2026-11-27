//! Loss models for power semiconductors.
//!
//! Phase 0 model for a MOSFET:
//! - conduction loss `P_cond = I_rms² · R_DS(on)(T_j)` with a linear temperature coefficient,
//! - switching loss `P_sw = f_sw · (E_on + E_off) · (I / I_ref) · (V / V_ref)`, i.e. the
//!   datasheet energies scaled linearly from their test conditions.
//!
//! Further models:
//! - [`igbt`]: IGBT and freewheeling diode (threshold voltage + slope resistance, scaled
//!   E_on/E_off/E_rec),
//! - [`table`]: switching-energy lookup tables E(I, V, T_j) with trilinear interpolation.

use serde::{Deserialize, Serialize};

pub mod igbt;
pub mod table;

pub use igbt::{DiodeParams, EnergyScaling, IgbtParams, SwitchOperatingPoint};
pub use table::{Extrapolation, SwitchingEnergyTable, TableValue};

/// MOSFET parameters taken from a datasheet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosfetParams {
    /// On-state resistance at 25 °C in Ω.
    pub r_ds_on_25: f64,
    /// Linear temperature coefficient of R_DS(on) in 1/K (e.g. 0.006 for +0.6 %/K).
    pub r_ds_on_tc: f64,
    /// Turn-on energy at the reference point in J.
    pub e_on_ref: f64,
    /// Turn-off energy at the reference point in J.
    pub e_off_ref: f64,
    /// Reference current of the switching energies in A.
    pub i_ref: f64,
    /// Reference voltage of the switching energies in V.
    pub v_ref: f64,
}

/// Loss breakdown in W.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Losses {
    /// Conduction loss in W.
    pub conduction: f64,
    /// Switching loss in W (for a diode: reverse-recovery loss).
    pub switching: f64,
}

impl Losses {
    /// Sum of conduction and switching loss in W.
    pub fn total(&self) -> f64 {
        self.conduction + self.switching
    }
}

impl std::ops::Add for Losses {
    type Output = Losses;
    fn add(self, o: Losses) -> Losses {
        Losses {
            conduction: self.conduction + o.conduction,
            switching: self.switching + o.switching,
        }
    }
}

impl MosfetParams {
    /// R_DS(on) in Ω at junction temperature `t_j` in °C.
    pub fn r_ds_on(&self, t_j: f64) -> f64 {
        self.r_ds_on_25 * (1.0 + self.r_ds_on_tc * (t_j - 25.0))
    }

    /// Conduction loss for an RMS current `i_rms` at junction temperature `t_j`.
    pub fn conduction_loss(&self, i_rms: f64, t_j: f64) -> f64 {
        i_rms * i_rms * self.r_ds_on(t_j)
    }

    /// Switching loss for hard switching of current `i` at voltage `v` with frequency `f_sw`.
    pub fn switching_loss(&self, i: f64, v: f64, f_sw: f64) -> f64 {
        f_sw * (self.e_on_ref + self.e_off_ref) * (i / self.i_ref) * (v / self.v_ref)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fet() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 0.010,
            r_ds_on_tc: 0.005,
            e_on_ref: 100e-6,
            e_off_ref: 50e-6,
            i_ref: 20.0,
            v_ref: 400.0,
        }
    }

    #[test]
    fn r_ds_on_temperature() {
        assert!((fet().r_ds_on(125.0) - 0.015).abs() < 1e-12);
    }

    #[test]
    fn conduction_and_switching() {
        let f = fet();
        assert!((f.conduction_loss(10.0, 25.0) - 1.0).abs() < 1e-12);
        // At the reference point: 150 µJ · 10 kHz = 1.5 W.
        assert!((f.switching_loss(20.0, 400.0, 10e3) - 1.5).abs() < 1e-12);
        // Half current, half voltage → a quarter.
        assert!((f.switching_loss(10.0, 200.0, 10e3) - 0.375).abs() < 1e-12);
    }
}
