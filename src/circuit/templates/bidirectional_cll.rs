//! Bidirectional CLL resonant converter template (simulation modes 2 and 3).

use serde::{Deserialize, Serialize};

use super::resonant::{validate, Spec, RESONANT_SNUBBER_REL};
use super::{TemplateCircuit, TemplateDevice};
use crate::topology::{BidirectionalCllOperatingPoint, PowerDirection};
use crate::{Error, Result};

/// Part of L_s placed on the secondary winding of the [`BidirectionalCllTemplate`]
/// transformer, referred (dimensionless): the transformer element needs a leakage on every
/// winding, while the tank of Hillers et al. 2012 has L_s only on the primary side of L_p.
/// With 1e-4 the referred secondary leakage is 1e-4·L_s and L_σ1 = (1 − 1e-4)·L_s.
pub const CLL_SECONDARY_LEAKAGE_REL: f64 = 1e-4;

/// Mode-2/3 circuit of the bidirectional CLL resonant converter (Hillers, Christen, Biela,
/// EPE-PEMC 2012) between two ideal DC sources (mode-1 model:
/// [`crate::topology::bidirectional_cll`]).
///
/// Netlist (nodes `in`, `a`, `b`, `x`, `c`, `d`, `out`, `out_n`, `s`, numbered in this order
/// of first appearance; elements in this order):
///
/// ```text
/// V_1: in → 0 (v_in, the DC link)
/// P_a+: in → a   P_a-: a → 0   P_b+: in → b   P_b-: b → 0         (primary bridge)
/// C_s: a → x (c_s)
/// T: x → b (winding 1, dot at x, N_1 = n, L_σ1 = (1 − ε)·l_s, R = 0, L_m = l_p)
/// T.2: c → d (winding 2, dot at c, N_2 = 1, L_σ2 = ε·l_s/n², R = 0)
/// S_c+: out → c  S_c-: c → out_n  S_d+: out → d  S_d-: d → out_n  (secondary bridge)
/// C_sn: c → s, R_sn: s → d (forward) or C_sn: a → s, R_sn: s → b (reverse)
/// V_2: out → out_n (v_out, the battery)
/// ```
///
/// with ε = [`BidirectionalCllTemplate::secondary_leakage_rel`] (default
/// [`CLL_SECONDARY_LEAKAGE_REL`]). Driving and receiving bridge, snubber
/// (`k_snubber` relative to C_s), devices and states as for
/// [`super::CllcTemplate`] (without C_r2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BidirectionalCllTemplate {
    /// Mode-1 operating point the circuit is built for (SI units), including the power
    /// direction.
    pub operating_point: BidirectionalCllOperatingPoint,
    /// Dead time before each turn-on of the driving bridge in s (0, or in [1e-6·T, T/2)); > 0
    /// needs a body diode in every position.
    pub t_dead: f64,
    /// Snubber capacitance across the receiving bridge, referred to the primary, as a
    /// fraction of C_s (dimensionless, finite, > 0; see [`super::CllcTemplate`]).
    pub k_snubber: f64,
    /// Part ε of L_s that sits on the secondary winding, referred (dimensionless, in (0, 1);
    /// default [`CLL_SECONDARY_LEAKAGE_REL`]). A numerical parameter, not a physical one: the
    /// tank of the paper has no secondary leakage, so the circuit differs from it by this
    /// share of L_s, and at a point where the power is sensitive to the tank
    /// ((f/P)·dP/df = −46 at 450 V → 30 V, 150 kHz) it shifts the power by about 0.1 % at
    /// ε = 1e-4 (`tests/resonant_converters.rs`); with ε = 1e-6 the template reproduces the
    /// snubber-free exact circuit to better than 0.02 %, at a slightly stiffer winding
    /// model. Lower it together with `k_snubber` where accuracy at a sensitive point matters.
    #[serde(default = "default_secondary_leakage_rel")]
    pub secondary_leakage_rel: f64,
    /// One device per switch position (primary bridge, then secondary bridge), exactly
    /// [`crate::topology::RESONANT_SWITCHES`].
    pub devices: Vec<TemplateDevice>,
}

fn default_secondary_leakage_rel() -> f64 {
    CLL_SECONDARY_LEAKAGE_REL
}

impl BidirectionalCllTemplate {
    /// The template of the mode-1 operating point `op` with `devices` (one per switch
    /// position): no dead time, `k_snubber` = [`RESONANT_SNUBBER_REL`], `secondary_leakage_rel`
    /// = [`CLL_SECONDARY_LEAKAGE_REL`].
    ///
    /// # Errors
    ///
    /// Those of [`Self::validate`].
    pub fn from_operating_point(
        op: &BidirectionalCllOperatingPoint,
        devices: Vec<TemplateDevice>,
    ) -> Result<Self> {
        let t = Self {
            operating_point: *op,
            t_dead: 0.0,
            k_snubber: RESONANT_SNUBBER_REL,
            secondary_leakage_rel: CLL_SECONDARY_LEAKAGE_REL,
            devices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Checks the operating point ([`BidirectionalCllOperatingPoint::validate`]), `t_dead`,
    /// `k_snubber`, `secondary_leakage_rel`, the device count and the devices
    /// ([`crate::Error::InvalidParameter`]). Reverse power flow with V_1 ≥ n·V_2 is
    /// [`Error::Unsupported`]: the 50 % square-wave drive of the template cannot step up in
    /// reverse; that needs the clamped modulation of Hillers et al. 2012 (eqs. 8–20), which
    /// is not implemented (as in mode 1, [`BidirectionalCllOperatingPoint::fha`]).
    pub fn validate(&self) -> Result<()> {
        let op = &self.operating_point;
        op.validate()?;
        if op.direction == PowerDirection::Reverse && op.v_in >= op.n * op.v_out {
            return Err(Error::Unsupported(format!(
                "bidirectional CLL reverse with V_1 > n·V_2 needs the clamped modulation \
                 (Hillers 2012 eq. 8–20); here V_1 = {} V, n·V_2 = {} V",
                op.v_in,
                op.n * op.v_out
            )));
        }
        let eps = self.secondary_leakage_rel;
        if !(eps.is_finite() && eps > 0.0 && eps < 1.0) {
            return Err(Error::InvalidParameter(format!(
                "secondary_leakage_rel = {eps} must be finite and in (0, 1)"
            )));
        }
        validate(
            "bidirectional CLL",
            op.f_sw,
            self.t_dead,
            self.k_snubber,
            &self.devices,
        )
    }

    /// The circuit at junction temperatures `t_j` (°C, one per device).
    pub(super) fn build(&self, t_j: &[f64]) -> Result<TemplateCircuit> {
        let op = &self.operating_point;
        let eps = self.secondary_leakage_rel;
        Spec {
            name: "bidirectional CLL",
            v_1: op.v_in,
            v_2: op.v_out,
            n: op.n,
            c_1: ("C_s", op.c_s),
            l_1: (1.0 - eps) * op.l_s,
            c_2: None,
            l_2: eps * op.l_s / (op.n * op.n),
            l_m: op.l_p,
            f_sw: op.f_sw,
            direction: op.direction,
            t_dead: self.t_dead,
            c_oss: op.c_oss,
            k_snubber: self.k_snubber,
            devices: &self.devices,
            start: op.tank()?.start_state().ok(),
        }
        .build(t_j)
    }
}
