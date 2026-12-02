//! Isolated phase-shifted full-bridge DC-DC converter (PSFB) in continuous conduction mode,
//! simulation mode 1.
//!
//! # Circuit
//!
//! A primary full bridge of four MOSFETs on V_in (leg a: `a_upper`, `a_lower`; leg b:
//! `b_upper`, `b_lower`) drives the primary winding from the midpoint A of leg a to the
//! midpoint B of leg b through the leakage (plus external resonant) inductance L_lk, referred
//! to the primary. The transformer has the turns ratio n = N_p/N_s and an infinite
//! magnetizing inductance in this model. A full-bridge rectifier (four diodes, or four
//! synchronous MOSFETs driven like ideal diodes) feeds the output inductor L_o and the output
//! held at V_out, which carries the load current I_out.
//!
//! Each leg runs at 50 % duty without dead time; leg b lags leg a by the phase shift that
//! sets the primary duty D (fraction of each half period in which ±V_in is applied). Leg a is
//! the **leading leg** (it ends the power-transfer interval), leg b the **lagging leg** (it
//! starts the next half period). Rectifier positions: `a_upper` is the diode from the dotted
//! secondary terminal s1 to the positive output rail, `a_lower` from the negative rail to s1,
//! `b_upper` from s2 to the positive rail, `b_lower` from the negative rail to s2.
//!
//! # Waveforms (one half period T_h = 1/(2·f_sw), t = 0 at the lagging-leg transition)
//!
//! Assumptions: ideal switches and rectifiers (no conduction drops in the waveforms), no dead
//! time, infinite magnetizing inductance, output inductor large against the leakage referred
//! to the secondary (L_o ≫ L_lk/n², so the output-inductor slopes are those of an ideal buck),
//! output inductor in CCM. Sources: Sabate, Vlatkovic, Ridley, Lee, Cho, "Design
//! considerations for high-voltage high-power full-bridge zero-voltage-switched PWM
//! converter", IEEE APEC 1990, pp. 275–284 (intervals, duty-cycle loss, ZVS energy of the two
//! legs); Mohan, Undeland, Robbins, *Power Electronics*, 3rd ed., ch. 10 (full-bridge
//! forward-derived converter, V_o = 2·(N_s/N_p)·D_M·V_d with D_M ≤ 0.5 per switch pair, i.e.
//! V_o = D·V_d/n with D = 2·D_M); Erickson & Maksimović, *Fundamentals of Power Electronics*,
//! 3rd ed., ch. 6 (full-bridge isolated buck, M = D/n with n = N_p/N_s here).
//!
//! 1. **Effective duty.** The rectifier output is V_in/n during the effective duty D_eff·T_h
//!    and 0 otherwise. Volt-second balance on L_o gives `V_out = D_eff·V_in/n`, so
//!    `D_eff = n·V_out/V_in` (dimensionless, < 1).
//! 2. **Output inductor.** It rises by the peak-to-peak ripple ΔI during D_eff·T_h from the
//!    valley `I_v = I_out − ΔI/2` to the peak `I_p = I_out + ΔI/2` and falls with
//!    `m_f = V_out/L_o = ΔI/((1 − D_eff)·T_h)` (A/s) otherwise (buck triangle, mean I_out).
//!    `L_o = V_out·(1 − D_eff)·T_h/ΔI`.
//! 3. **Commutation (duty-cycle loss).** At t = 0 the lagging leg applies V_in while the
//!    primary still carries −I_0/n. All four rectifiers conduct, the secondary is shorted and
//!    V_in drives the primary current up through L_lk at V_in/L_lk until it meets the reflected
//!    inductor current, which keeps falling at m_f:
//!    `−I_0/n + V_in·t_c/L_lk = (I_0 − m_f·t_c)/n` with `I_0 = I_v + m_f·t_c`, so
//!
//!    `t_c = 2·L_lk·I_v/(n·V_in − L_lk·m_f)`,  `ΔD = t_c/T_h`,  `D = D_eff + ΔD`.
//!
//!    For ΔI → 0 this is the textbook duty-cycle loss `ΔD = 4·L_lk·f_sw·I_out/(n·V_in)`
//!    (Sabate et al. 1990). I_0 is the output-inductor current at the start of the
//!    commutation (A).
//! 4. **Power transfer** (D_eff·T_h): primary current `i_L/n` from I_v/n to I_p/n.
//! 5. **Freewheeling** ((1 − D)·T_h, after the leading-leg transition): the primary is
//!    shorted by the lower (or upper) switches, the primary current follows `i_L/n` from
//!    I_p/n down to I_0/n.
//!
//! The negative half period mirrors the positive one.
//!
//! # Currents
//!
//! The primary current is piecewise linear; a segment from x to y over τ has `∫i = τ·(x+y)/2`
//! and `∫i² = τ·(x² + x·y + y²)/3` (Erickson & Maksimović, app. A). With the segment integrals
//! `Q_1` (commutation, −I_0/n → I_v/n over t_c), `Q_2` (power transfer, I_v/n → I_p/n over
//! D_eff·T_h) and `Q_3` (freewheeling, I_p/n → I_0/n over (1 − D)·T_h):
//!
//! - every primary switch carries the primary current during one half period, so
//!   `I_rms,sw² = I_rms,pri²/2` for all four;
//! - average drain-to-source current: leading leg `(Q_1 + Q_2 − Q_3)/T`, lagging leg
//!   `(Q_1 + Q_2 + Q_3)/T` (a leading switch conducts the freewheeling interval of the other
//!   half period in reverse, a lagging switch that of its own half period forward);
//! - each rectifier conducts `(i_L + n·i_p)/2` during both commutations (the bridge splits
//!   the currents symmetrically while all four conduct) and `i_L` between them: segments
//!   0 → I_v (t_c), I_v → I_p (D_eff·T_h), I_p → I_0 ((1 − D)·T_h), I_0 → 0 (t_c), then
//!   zero; its mean is I_out/2.
//!
//! # Switching losses and ZVS
//!
//! Every primary turn-on happens with the current in the body-diode direction, so it is
//! zero-voltage switched when the stored energy can swing the leg's two output capacitances
//! (`c_oss` each, energy-equivalent, linear model): `½·L·I² ≥ C_oss·V_in²`
//! (Sabate et al. 1990; Erickson & Maksimović, ch. "Soft Switching", resonant ZVS
//! transition). The **leading leg** switches at I_p/n with the reflected output inductor in
//! series, `L = L_lk + n²·L_o`; the **lagging leg** switches at I_0/n with only `L = L_lk`
//! (the rectifier shorts the secondary). The node voltage swings resonantly by
//! `ΔV = I·√(L/(2·C_oss))`; if ΔV < V_in the switch turns on at the residual voltage
//! `V_r = V_in − ΔV` and dissipates the energy of both capacitances, `C_oss·V_r²` (charging
//! and discharging a linear capacitor through a resistive path by V_r each dissipates
//! ½·C_oss·V_r²). The datasheet E_on (a hard turn-on into a forward current) is not used.
//!
//! Every turn-off interrupts a forward current: leading switches at I_p/n, lagging switches
//! at I_0/n, with `E_off = E_off,ref·(I/I_ref)·(V_in/V_ref)` (linear scaling as
//! [`MosfetParams::switching_loss`]; conservative for a capacitively snubbed turn-off).
//!
//! The rectifiers turn off at the end of the commutation after commutating I_0 with a slope
//! set by L_lk; the recovery loss is `f_sw·E_rec(I_0, V_in/n, T_j)` per rectifier
//! ([`DiodeParams::recovery_loss`]). A synchronous rectifier
//! ([`synchronous_rectifier`]) has no recovery energy.
//!
//! # Outside this model
//!
//! Magnetizing current (it would help the lagging-leg ZVS), dead time and its body-diode
//! conduction, the duration of the ZVS transitions, conduction drops in the waveforms (they
//! would raise D), the rectifier ringing with the transformer capacitance, DCM of the output
//! inductor (I_v < 0 is rejected) and transformer and inductor losses. The secondary leakage
//! L_lk/n² is in series with L_o whenever one rectifier pair conducts; neglecting it (the
//! assumption L_o ≫ L_lk/n²) overstates the ripple by about the factor 1 + L_lk/(n²·L_o)
//! and so the turn-off currents by that share of ΔI/2 (quantified against mode 3 in
//! `tests/full_bridge_reference.rs`). Simulation mode 3
//! ([`crate::circuit::templates::FullBridgeTemplate`]) has no output capacitances: it agrees
//! with this model for `c_oss = 0`, and it sees the rectifier current decay to zero during
//! the commutation, so it charges no recovery energy.

use serde::{Deserialize, Serialize};

use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::losses::{DiodeParams, EnergyScaling, Losses, MosfetParams};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures, ThermalNetwork};
use crate::{Error, Result};

/// Number of primary switches and of rectifier positions.
pub const FULL_BRIDGE_POSITIONS: usize = 4;

/// Number of devices of the full bridge: four primary switches, then four rectifiers.
pub const FULL_BRIDGE_DEVICES: usize = 2 * FULL_BRIDGE_POSITIONS;

/// Operating point of the phase-shifted full bridge (SI units; see the module documentation
/// for the circuit and the assumptions).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeOperatingPoint {
    /// Input DC voltage V_in in V (finite, > 0).
    pub v_in: f64,
    /// Output DC voltage V_out in V (finite, > 0, n·V_out < V_in).
    pub v_out: f64,
    /// Output (load) DC current I_out in A (finite, ≥ 0, ≥ ΔI/2 for CCM).
    pub i_out: f64,
    /// Transformer turns ratio n = N_p/N_s, primary over secondary turns (dimensionless,
    /// finite, > 0).
    pub n: f64,
    /// Leakage plus external resonant inductance L_lk referred to the primary in H (finite,
    /// ≥ 0).
    pub l_lk: f64,
    /// Peak-to-peak output-inductor ripple current ΔI in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency f_sw of each leg in Hz (finite, > 0); the output ripple has 2·f_sw.
    pub f_sw: f64,
    /// Energy-equivalent output capacitance C_o(er) of each primary switch plus any external
    /// capacitance across it, in F (finite, ≥ 0; default 0: lossless transitions). Sets the
    /// ZVS condition and the capacitive turn-on loss (module documentation). Not serialised
    /// when 0, so a project file without it stays as written.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub c_oss: f64,
}

/// Serde helper: `x == 0`.
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Waveform quantities of the phase-shifted full bridge at an operating point (module
/// documentation, steps 1 to 5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeWaveforms {
    /// Primary duty D = D_eff + ΔD (dimensionless, 0 ≤ D ≤ 1): fraction of each half period
    /// with ±V_in on the primary; the phase shift between the legs is π·D rad.
    pub duty: f64,
    /// Effective (secondary) duty D_eff = n·V_out/V_in (dimensionless, 0 < D_eff < 1).
    pub duty_eff: f64,
    /// Duty-cycle loss ΔD = t_c/T_h (dimensionless, ≥ 0).
    pub duty_loss: f64,
    /// Commutation (rectifier overlap) time t_c in s (≥ 0).
    pub t_commutation: f64,
    /// Output inductance L_o = V_out·(1 − D_eff)·T_h/ΔI in H; `None` for ΔI = 0 (infinite).
    pub l_out: Option<f64>,
    /// Output-inductor valley current I_v = I_out − ΔI/2 in A (≥ 0), at the end of the
    /// commutation.
    pub i_valley: f64,
    /// Output-inductor peak current I_p = I_out + ΔI/2 in A, at the leading-leg transition.
    pub i_peak: f64,
    /// Output-inductor current I_0 = I_v + m_f·t_c in A at the lagging-leg transition (start
    /// of the commutation).
    pub i_commutation: f64,
    /// RMS primary (transformer) current in A.
    pub i_primary_rms: f64,
    /// RMS current of each primary switch in A (all four equal).
    pub i_switch_rms: f64,
    /// Average drain-to-source current of each leading-leg (a) switch in A.
    pub i_switch_avg_leading: f64,
    /// Average drain-to-source current of each lagging-leg (b) switch in A.
    pub i_switch_avg_lagging: f64,
    /// Average input current in A (power drawn from V_in divided by V_in).
    pub i_in_avg: f64,
    /// RMS forward current of each rectifier in A.
    pub i_rectifier_rms: f64,
    /// Average forward current of each rectifier in A (I_out/2).
    pub i_rectifier_avg: f64,
    /// Primary current at the leading-leg transitions, I_p/n, in A.
    pub i_leading: f64,
    /// Primary current at the lagging-leg transitions, I_0/n, in A.
    pub i_lagging: f64,
    /// Energy ½·L_lk·(I_0/n)² in J stored in the leakage inductance at the lagging-leg
    /// transition, the energy available to swing the lagging leg (the rectifier shorts the
    /// secondary, so only L_lk drives the transition; Sabate et al., APEC 1990, lagging-leg
    /// ZVS condition ½·L_lk·I² ≥ C_oss·V_in²). [`Self::zvs_lagging`] compares it with
    /// C_oss·V_in² (module docs).
    pub e_zvs_lagging: f64,
    /// True if the leading leg turns on at zero voltage (½·(L_lk + n²·L_o)·(I_p/n)² ≥
    /// C_oss·V_in²).
    pub zvs_leading: bool,
    /// True if the lagging leg turns on at zero voltage (½·L_lk·(I_0/n)² ≥ C_oss·V_in²).
    pub zvs_lagging: bool,
    /// Residual drain-source voltage at the leading-leg turn-on in V (0 with ZVS).
    pub v_residual_leading: f64,
    /// Residual drain-source voltage at the lagging-leg turn-on in V (0 with ZVS).
    pub v_residual_lagging: f64,
}

/// Losses of the phase-shifted full bridge: one [`Losses`] (W) per device.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeLosses {
    /// The waveform quantities the losses are computed from.
    pub waveforms: FullBridgeWaveforms,
    /// Primary switches in the order a_upper, a_lower, b_upper, b_lower: conduction
    /// I_rms²·R_DS(on)(T_j) and switching (E_off plus capacitive turn-on loss) in W.
    pub primary: [Losses; FULL_BRIDGE_POSITIONS],
    /// Rectifiers in the same order: conduction V_F0·I_avg + r_F·I_rms² and reverse recovery
    /// (as [`Losses::switching`]) in W.
    pub rectifier: [Losses; FULL_BRIDGE_POSITIONS],
}

impl FullBridgeLosses {
    /// Total device loss in W.
    pub fn total(&self) -> f64 {
        self.primary
            .iter()
            .chain(&self.rectifier)
            .map(Losses::total)
            .sum()
    }

    /// The eight device losses in W: the primary switches, then the rectifiers (the order of
    /// the study's part roles).
    pub fn devices(&self) -> Vec<Losses> {
        self.primary
            .iter()
            .chain(&self.rectifier)
            .copied()
            .collect()
    }
}

/// Result of [`FullBridgeOperatingPoint::losses_coupled`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeThermalResult {
    /// Losses at the junction temperatures below.
    pub losses: FullBridgeLosses,
    /// Junction temperature per device in °C (primary switches, then rectifiers).
    pub t_j: Vec<f64>,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

/// Result of [`FullBridgeOperatingPoint::losses_coupled_shared_heatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FullBridgeSharedHeatsinkResult {
    /// Losses at the junction temperatures of `temperatures`.
    pub losses: FullBridgeLosses,
    /// Junction, case and heat-sink temperatures in °C (devices in the order of
    /// [`FullBridgeLosses::devices`]).
    pub temperatures: SharedHeatsinkTemperatures,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

/// A synchronous rectifier MOSFET as the rectifier model of the full bridge: driven like an
/// ideal diode (on exactly while the diode would conduct), so its on-state is
/// v = R_DS(on)(T_j)·i (V_F0 = 0, r_F = R_DS(on) with the same linear temperature
/// coefficient) and it has no switching or recovery energy (it turns on and off at zero
/// voltage). The MOSFET's E_on/E_off are not used.
pub fn synchronous_rectifier(m: &MosfetParams) -> DiodeParams {
    DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.0,
        v_f0_tc: 0.0,
        r_f_ref: m.r_ds_on_25,
        r_f_tc: m.r_ds_on_tc,
        e_rec_ref: 0.0,
        e_scaling: EnergyScaling::linear(1.0, 1.0, 25.0),
    }
}

/// Mode-1 losses of the phase-shifted full bridge, see
/// [`FullBridgeOperatingPoint::losses`].
///
/// # Errors
///
/// Those of [`FullBridgeOperatingPoint::losses`].
pub fn full_bridge_losses(
    op: &FullBridgeOperatingPoint,
    primary: &[MosfetParams; FULL_BRIDGE_POSITIONS],
    rectifier: &[DiodeParams; FULL_BRIDGE_POSITIONS],
    t_j: &[f64; FULL_BRIDGE_DEVICES],
) -> Result<FullBridgeLosses> {
    op.losses(primary, rectifier, t_j)
}

/// ∫x dt of a linear segment from `x` to `y` over `tau` (s): τ·(x + y)/2.
fn seg_int(tau: f64, x: f64, y: f64) -> f64 {
    tau * (x + y) / 2.0
}

/// ∫x² dt of a linear segment from `x` to `y` over `tau` (s): τ·(x² + x·y + y²)/3.
fn seg_sq(tau: f64, x: f64, y: f64) -> f64 {
    tau * (x * x + x * y + y * y) / 3.0
}

/// Residual voltage in V after a resonant ZVS transition of a leg node: current `i` (A, ≥ 0)
/// in inductance `l` (H, ≥ 0, `None` = infinite) swings two capacitances `c_oss` (F) from
/// 0 to `v_in` (V); module documentation.
fn residual_voltage(v_in: f64, c_oss: f64, l: Option<f64>, i: f64) -> f64 {
    if c_oss == 0.0 {
        return 0.0;
    }
    match l {
        None if i > 0.0 => 0.0,
        None => v_in,
        Some(l) => (v_in - i * (l / (2.0 * c_oss)).sqrt()).max(0.0),
    }
}

impl FullBridgeOperatingPoint {
    /// Checks the operating point: all fields finite; `v_in`, `v_out`, `n`, `f_sw` > 0;
    /// `i_out`, `l_lk`, `i_ripple`, `c_oss` ≥ 0; D_eff = n·V_out/V_in < 1; output inductor in
    /// CCM (ΔI ≤ 2·I_out); `n·V_in > L_lk·m_f` (the primary current rises faster than the
    /// reflected inductor current falls) and D = D_eff + ΔD ≤ 1 (the duty-cycle loss leaves
    /// the operating point reachable). Returns [`Error::InvalidParameter`] otherwise.
    pub fn validate(&self) -> Result<()> {
        self.waveforms().map(drop)
    }

    fn check_fields(&self) -> Result<()> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("full-bridge: {m}")));
        let fields = [
            ("v_in (V)", self.v_in, true),
            ("v_out (V)", self.v_out, true),
            ("i_out (A)", self.i_out, false),
            ("n", self.n, true),
            ("l_lk (H)", self.l_lk, false),
            ("i_ripple (A)", self.i_ripple, false),
            ("f_sw (Hz)", self.f_sw, true),
            ("c_oss (F)", self.c_oss, false),
        ];
        for (name, x, positive) in fields {
            let ok = x.is_finite() && if positive { x > 0.0 } else { x >= 0.0 };
            if !ok {
                let r = if positive { "> 0" } else { "≥ 0" };
                return bad(format!("{name} = {x} must be finite and {r}"));
            }
        }
        Ok(())
    }

    /// The waveform quantities of the module documentation (steps 1 to 5, currents, ZVS).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an operating point that [`Self::validate`] rejects or
    /// a non-finite result.
    pub fn waveforms(&self) -> Result<FullBridgeWaveforms> {
        self.check_fields()?;
        let bad = |m: String| Err(Error::InvalidParameter(format!("full-bridge: {m}")));
        let n = self.n;
        let t_h = 0.5 / self.f_sw;
        let d_eff = n * self.v_out / self.v_in;
        if d_eff >= 1.0 {
            return bad(format!(
                "n·V_out/V_in = {d_eff} must be < 1 (V_out = {} V not reachable from V_in/n = \
                 {} V)",
                self.v_out,
                self.v_in / n
            ));
        }
        let i_v = self.i_out - 0.5 * self.i_ripple;
        let i_p = self.i_out + 0.5 * self.i_ripple;
        if i_v < 0.0 {
            return bad(format!(
                "the output inductor is in DCM (I_out − ΔI/2 = {i_v} A < 0); only CCM is \
                 modelled"
            ));
        }
        // Falling slope of the output-inductor current (A/s): V_out/L_o.
        let m_f = self.i_ripple / ((1.0 - d_eff) * t_h);
        let den = n * self.v_in - self.l_lk * m_f;
        if den <= 0.0 {
            return bad(format!(
                "n·V_in = {} V must exceed L_lk·V_out/L_o = {} V (output inductor too small \
                 against the leakage)",
                n * self.v_in,
                self.l_lk * m_f
            ));
        }
        let t_c = 2.0 * self.l_lk * i_v / den;
        let duty_loss = t_c / t_h;
        let duty = d_eff + duty_loss;
        if duty > 1.0 {
            return bad(format!(
                "the duty-cycle loss ΔD = {duty_loss} makes D = D_eff + ΔD = {duty} > 1: the \
                 operating point is not reachable (reduce L_lk or n·V_out/V_in)"
            ));
        }
        let i_0 = i_v + m_f * t_c;
        let t_a = d_eff * t_h;
        let t_f = (t_h - t_c - t_a).max(0.0);
        // Primary current segments of the positive half period (A).
        let segs = [
            (t_c, -i_0 / n, i_v / n),
            (t_a, i_v / n, i_p / n),
            (t_f, i_p / n, i_0 / n),
        ];
        let q: Vec<f64> = segs.iter().map(|&(t, x, y)| seg_int(t, x, y)).collect();
        let ms_pri = segs.iter().map(|&(t, x, y)| seg_sq(t, x, y)).sum::<f64>() / t_h;
        let period = 2.0 * t_h;
        // Rectifier current over one period (A).
        let rect = [
            (t_c, 0.0, i_v),
            (t_a, i_v, i_p),
            (t_f, i_p, i_0),
            (t_c, i_0, 0.0),
        ];
        let ms_rect = rect.iter().map(|&(t, x, y)| seg_sq(t, x, y)).sum::<f64>() / period;
        let avg_rect = rect.iter().map(|&(t, x, y)| seg_int(t, x, y)).sum::<f64>() / period;
        let l_out = (self.i_ripple > 0.0).then(|| self.v_out * (1.0 - d_eff) * t_h / self.i_ripple);
        let i_leading = i_p / n;
        let i_lagging = i_0 / n;
        let l_leading = l_out.map(|l| self.l_lk + n * n * l);
        let v_res_lead = residual_voltage(self.v_in, self.c_oss, l_leading, i_leading);
        let v_res_lag = residual_voltage(self.v_in, self.c_oss, Some(self.l_lk), i_lagging);
        let w = FullBridgeWaveforms {
            duty,
            duty_eff: d_eff,
            duty_loss,
            t_commutation: t_c,
            l_out,
            i_valley: i_v,
            i_peak: i_p,
            i_commutation: i_0,
            i_primary_rms: ms_pri.max(0.0).sqrt(),
            i_switch_rms: (0.5 * ms_pri).max(0.0).sqrt(),
            i_switch_avg_leading: (q[0] + q[1] - q[2]) / period,
            i_switch_avg_lagging: (q[0] + q[1] + q[2]) / period,
            i_in_avg: (q[0] + q[1]) / t_h,
            i_rectifier_rms: ms_rect.max(0.0).sqrt(),
            i_rectifier_avg: avg_rect,
            i_leading,
            i_lagging,
            e_zvs_lagging: 0.5 * self.l_lk * i_lagging * i_lagging,
            zvs_leading: v_res_lead == 0.0,
            zvs_lagging: v_res_lag == 0.0,
            v_residual_leading: v_res_lead,
            v_residual_lagging: v_res_lag,
        };
        let all = [
            w.duty,
            w.t_commutation,
            w.l_out.unwrap_or(0.0),
            w.i_commutation,
            w.i_primary_rms,
            w.i_switch_avg_leading,
            w.i_switch_avg_lagging,
            w.i_in_avg,
            w.i_rectifier_rms,
            w.i_rectifier_avg,
            w.v_residual_leading,
            w.v_residual_lagging,
            w.e_zvs_lagging,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(w)
        } else {
            bad(format!(
                "non-finite waveform quantity (overflow) for {self:?}"
            ))
        }
    }

    /// Output power P_out = V_out·I_out in W (the delivered power; the converter is
    /// unidirectional).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]).
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("full-bridge p_out", self.v_out * self.i_out)
    }

    /// Device losses at the junction temperatures `t_j` (°C; the four primary switches, then
    /// the four rectifiers, order a_upper, a_lower, b_upper, b_lower) with the MOSFET models
    /// `primary` and the rectifier models `rectifier` (a diode, or a synchronous rectifier
    /// from [`synchronous_rectifier`]), see the module documentation.
    ///
    /// Primary switch k: conduction `I_rms,sw²·R_DS(on)(T_j)`; switching
    /// `f_sw·(E_off(I_off, V_in) + C_oss·V_r²)` with I_off = I_p/n and V_r = residual voltage
    /// of the leading leg (a) or I_off = I_0/n and the lagging residual voltage (b).
    /// Rectifier k: conduction `V_F0(T_j)·I_avg + r_F(T_j)·I_rms²`, recovery
    /// `f_sw·E_rec(I_0, V_in/n, T_j)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]),
    /// invalid device parameters, a junction temperature that is not finite or not above
    /// −273.15 °C, a negative on-state resistance at that temperature, or a non-finite result.
    pub fn losses(
        &self,
        primary: &[MosfetParams; FULL_BRIDGE_POSITIONS],
        rectifier: &[DiodeParams; FULL_BRIDGE_POSITIONS],
        t_j: &[f64; FULL_BRIDGE_DEVICES],
    ) -> Result<FullBridgeLosses> {
        let w = self.waveforms()?;
        let tag = |what: &str, k: usize, e: Error| match e {
            Error::InvalidParameter(m) => {
                Error::InvalidParameter(format!("full-bridge {what} {}: {m}", POSITION[k]))
            }
            other => other,
        };
        let mut prim = [Losses::default(); FULL_BRIDGE_POSITIONS];
        for (k, (fet, l)) in primary.iter().zip(prim.iter_mut()).enumerate() {
            fet.validate().map_err(|e| tag("primary", k, e))?;
            let r = fet
                .r_ds_on_checked(t_j[k])
                .map_err(|e| tag("primary", k, e))?;
            let leading = k < 2;
            let (i_off, v_r) = if leading {
                (w.i_leading, w.v_residual_leading)
            } else {
                (w.i_lagging, w.v_residual_lagging)
            };
            let e_off = fet.e_off_ref * (i_off / fet.i_ref) * (self.v_in / fet.v_ref);
            let e_on = self.c_oss * v_r * v_r;
            *l = Losses {
                conduction: w.i_switch_rms * w.i_switch_rms * r,
                switching: self.f_sw * (e_off + e_on),
            };
        }
        let mut rect = [Losses::default(); FULL_BRIDGE_POSITIONS];
        let v_rev = self.v_in / self.n;
        for (k, (d, l)) in rectifier.iter().zip(rect.iter_mut()).enumerate() {
            let t = t_j[FULL_BRIDGE_POSITIONS + k];
            let cond = d
                .conduction_loss(w.i_rectifier_avg, w.i_rectifier_rms, t)
                .map_err(|e| tag("rectifier", k, e))?;
            let rec = d
                .recovery_loss(w.i_commutation, v_rev, self.f_sw, t)
                .map_err(|e| tag("rectifier", k, e))?;
            *l = Losses {
                conduction: cond,
                switching: rec,
            };
        }
        let res = FullBridgeLosses {
            waveforms: w,
            primary: prim,
            rectifier: rect,
        };
        let finite = res
            .primary
            .iter()
            .chain(&res.rectifier)
            .all(|l| l.conduction.is_finite() && l.switching.is_finite());
        if finite {
            Ok(res)
        } else {
            Err(Error::InvalidParameter(format!(
                "full-bridge losses are not finite (overflow) for {self:?}"
            )))
        }
    }

    /// Losses and junction temperatures with electro-thermal coupling, each device on its own
    /// thermal path: `r_th_ja` in K/W (finite, > 0; primary switches, then rectifiers),
    /// ambient `t_ambient` in °C. Solves `T_j,k = T_a + R_th,ja,k·P_k(T_j,k)` with
    /// [`solve_network_coupled`] and `options`.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::losses`], [`Error::InvalidParameter`] for an invalid thermal
    /// resistance, [`Error::ThermalRunaway`] or [`Error::NoConvergence`] from the iteration.
    pub fn losses_coupled(
        &self,
        primary: &[MosfetParams; FULL_BRIDGE_POSITIONS],
        rectifier: &[DiodeParams; FULL_BRIDGE_POSITIONS],
        r_th_ja: &[f64; FULL_BRIDGE_DEVICES],
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<FullBridgeThermalResult> {
        // Fail early (and with the device name) at ambient.
        self.losses(primary, rectifier, &[t_ambient; FULL_BRIDGE_DEVICES])?;
        let mut net = ThermalNetwork::new(FULL_BRIDGE_DEVICES);
        for (k, &r) in r_th_ja.iter().enumerate() {
            net.add_resistance(Some(k), None, r)?;
        }
        let nodes: Vec<usize> = (0..FULL_BRIDGE_DEVICES).collect();
        let res = solve_network_coupled(
            &net,
            &nodes,
            |t| {
                Ok(self
                    .losses_at(primary, rectifier, t)?
                    .iter()
                    .map(Losses::total)
                    .collect())
            },
            t_ambient,
            options,
        )?;
        let losses = self.losses(primary, rectifier, &to_array(&res.t_j)?)?;
        Ok(FullBridgeThermalResult {
            losses,
            t_j: res.t_j,
            iterations: res.iterations,
        })
    }

    /// Losses and junction temperatures of the eight devices on one shared heat sink
    /// (`heatsink.devices` in the order of [`FullBridgeLosses::devices`]), solved by
    /// [`SharedHeatsink::solve_coupled`] with `options` from ambient `t_ambient` in °C.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::losses`], [`Error::InvalidParameter`] for a heat sink without
    /// exactly eight devices or an invalid one, [`Error::ThermalRunaway`] or
    /// [`Error::NoConvergence`] from the iteration.
    pub fn losses_coupled_shared_heatsink(
        &self,
        primary: &[MosfetParams; FULL_BRIDGE_POSITIONS],
        rectifier: &[DiodeParams; FULL_BRIDGE_POSITIONS],
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<FullBridgeSharedHeatsinkResult> {
        if heatsink.devices.len() != FULL_BRIDGE_DEVICES {
            return Err(Error::InvalidParameter(format!(
                "full-bridge heat sink needs {FULL_BRIDGE_DEVICES} devices (four primary \
                 switches, four rectifiers), got {}",
                heatsink.devices.len()
            )));
        }
        self.losses(primary, rectifier, &[t_ambient; FULL_BRIDGE_DEVICES])?;
        let (temperatures, res) = heatsink.solve_coupled(
            |t| {
                Ok(self
                    .losses_at(primary, rectifier, t)?
                    .iter()
                    .map(Losses::total)
                    .collect())
            },
            t_ambient,
            options,
        )?;
        let losses = self.losses(primary, rectifier, &to_array(&res.t_j)?)?;
        Ok(FullBridgeSharedHeatsinkResult {
            losses,
            temperatures,
            iterations: res.iterations,
        })
    }

    /// [`Self::losses`] at a junction-temperature slice (°C) of length 8, as device losses.
    fn losses_at(
        &self,
        primary: &[MosfetParams; FULL_BRIDGE_POSITIONS],
        rectifier: &[DiodeParams; FULL_BRIDGE_POSITIONS],
        t_j: &[f64],
    ) -> Result<Vec<Losses>> {
        Ok(self.losses(primary, rectifier, &to_array(t_j)?)?.devices())
    }
}

/// Position names in role order.
const POSITION: [&str; FULL_BRIDGE_POSITIONS] = ["a_upper", "a_lower", "b_upper", "b_lower"];

fn to_array(t: &[f64]) -> Result<[f64; FULL_BRIDGE_DEVICES]> {
    t.try_into().map_err(|_| {
        Error::InvalidParameter(format!(
            "full bridge needs {FULL_BRIDGE_DEVICES} junction temperatures (°C), got {}",
            t.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The registry default: 400 V → 48 V, 20 A, n = 4, L_lk = 5 µH, ΔI = 4 A, 100 kHz.
    fn op() -> FullBridgeOperatingPoint {
        FullBridgeOperatingPoint {
            v_in: 400.0,
            v_out: 48.0,
            i_out: 20.0,
            n: 4.0,
            l_lk: 5e-6,
            i_ripple: 4.0,
            f_sw: 100e3,
            c_oss: 0.0,
        }
    }

    fn fet() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 50e-3,
            r_ds_on_tc: 0.01,
            e_on_ref: 15e-6,
            e_off_ref: 5e-6,
            i_ref: 15.0,
            v_ref: 400.0,
        }
    }

    fn diode() -> DiodeParams {
        DiodeParams {
            t_j_ref: 25.0,
            v_f0_ref: 0.7,
            v_f0_tc: -2e-3,
            r_f_ref: 10e-3,
            r_f_tc: 0.005,
            e_rec_ref: 20e-6,
            e_scaling: EnergyScaling::linear(20.0, 100.0, 25.0),
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(1e-300)
    }

    /// Hand values of the default point (module docs, steps 1–3):
    /// T_h = 5 µs, D_eff = 4·48/400 = 0.48, I_v = 18 A, I_p = 22 A,
    /// m_f = 4/(0.52·5e-6) = 1.538 461 5e6 A/s, L_o = 48·0.52·5e-6/4 = 31.2 µH,
    /// t_c = 2·5e-6·18/(1600 − 5e-6·1.538 461 5e6) = 1.8e-4/1592.307 69 = 113.043 48 ns,
    /// ΔD = t_c/T_h = 0.022 608 7, I_0 = 18 + 1.538 461 5e6·113.043 48e-9 = 18.173 913 A.
    #[test]
    fn default_point_by_hand() {
        let w = op().waveforms().unwrap();
        assert!(rel(w.duty_eff, 0.48) < 1e-12);
        assert!(rel(w.l_out.unwrap(), 31.2e-6) < 1e-12);
        assert!(
            rel(
                w.t_commutation,
                1.8e-4 / (1600.0 - 5e-6 * 4.0 / (0.52 * 5e-6))
            ) < 1e-12
        );
        assert!(rel(w.t_commutation, 113.043_478e-9) < 1e-7);
        assert!(rel(w.duty_loss, 0.022_608_7) < 1e-5);
        assert!(rel(w.duty, 0.502_608_7) < 1e-6);
        assert!(rel(w.i_commutation, 18.173_913) < 1e-7);
        assert_eq!((w.i_valley, w.i_peak), (18.0, 22.0));
        assert!(rel(w.i_leading, 5.5) < 1e-12);
        assert!(rel(w.i_lagging, 18.173_913 / 4.0) < 1e-7);
        // Lagging-leg ZVS energy ½·L_lk·(I_0/n)² = ½·5e-6·4.543 478² = 51.607 µJ.
        assert!(rel(w.e_zvs_lagging, 0.5 * 5e-6 * (18.173_913 / 4.0f64).powi(2)) < 1e-7);
        assert!(rel(w.e_zvs_lagging, 51.608e-6) < 1e-4);
        // Rectifier mean: the two rectifiers of a bridge leg share i_L, so I_out/2.
        assert!(rel(w.i_rectifier_avg, 10.0) < 1e-12);
    }

    /// Without leakage the primary current is i_L/n with alternating sign over the whole
    /// period, so I_rms,pri² = (I_out² + ΔI²/12)/n² (buck triangle, Erickson & Maksimović
    /// app. A); each switch carries it for half a period; each rectifier carries i_L for half
    /// a period: I_rms² = (I_out² + ΔI²/12)/2, I_avg = I_out/2; no duty-cycle loss.
    #[test]
    fn no_leakage_closed_forms() {
        let o = FullBridgeOperatingPoint { l_lk: 0.0, ..op() };
        let w = o.waveforms().unwrap();
        let ms = 20.0f64 * 20.0 + 16.0 / 12.0;
        assert_eq!(w.duty_loss, 0.0);
        assert_eq!(w.duty, 0.48);
        assert!(rel(w.i_primary_rms, (ms / 16.0).sqrt()) < 1e-12);
        assert!(rel(w.i_switch_rms, (ms / 32.0).sqrt()) < 1e-12);
        assert!(rel(w.i_rectifier_rms, (ms / 2.0).sqrt()) < 1e-12);
        assert!(rel(w.i_rectifier_avg, 10.0) < 1e-12);
        // Lossless energy balance: V_in·I_in = V_out·I_out exactly.
        assert!(rel(o.v_in * w.i_in_avg, 48.0 * 20.0) < 1e-12);
        // Average switch currents: the lagging switch conducts i_L/n forward for half a
        // period: I_out/(2n); the leading one conducts D_eff·T_h forward and the rest of a
        // half period in reverse: (D_eff − (1 − D_eff))·I_out/(2n) for ΔI = 0.
        let o0 = FullBridgeOperatingPoint { i_ripple: 0.0, ..o };
        let w0 = o0.waveforms().unwrap();
        assert!(rel(w0.i_switch_avg_lagging, 20.0 / 8.0) < 1e-12);
        assert!(rel(w0.i_switch_avg_leading, (0.48 - 0.52) * 20.0 / 8.0) < 1e-12);
        assert_eq!(w0.l_out, None);
    }

    /// Ripple → 0: the textbook duty-cycle loss ΔD = 4·L_lk·f_sw·I_out/(n·V_in) (Sabate et
    /// al. 1990): 4·5e-6·1e5·20/(4·400) = 0.025.
    #[test]
    fn duty_loss_matches_the_textbook_formula() {
        let o = FullBridgeOperatingPoint {
            i_ripple: 0.0,
            ..op()
        };
        let w = o.waveforms().unwrap();
        assert!(rel(w.duty_loss, 0.025) < 1e-12);
        assert!(rel(w.t_commutation, 2.0 * 5e-6 * 20.0 / 1600.0) < 1e-12);
        // With ΔI = 0 the primary current is a trapezoid: per half period a ramp −I/n → I/n
        // over t_c (mean square (I/n)²/3) and the flat value I/n for T_h − t_c.
        let i = 20.0 / 4.0;
        let ms = i * i * (1.0 - w.duty_loss) + i * i / 3.0 * w.duty_loss;
        assert!(rel(w.i_primary_rms, ms.sqrt()) < 1e-12);
    }

    /// Energy balance of the ideal waveforms: P_in = V_out·I_out up to the leakage energy
    /// the model neglects in the power-transfer interval (L_o ≫ L_lk/n²): the commutation
    /// segment integral is −m_f·t_c²/(2n), so P_in = V_out·I_out − V_in·m_f·t_c²/(2·n·T_h),
    /// here 0.197 W of 960 W.
    #[test]
    fn energy_balance() {
        let o = op();
        let w = o.waveforms().unwrap();
        let p_in = o.v_in * w.i_in_avg;
        let m_f = 4.0 / (0.52 * 5e-6);
        let expected = 960.0 - 400.0 * m_f * w.t_commutation.powi(2) / (2.0 * 4.0 * 5e-6);
        assert!(rel(p_in, expected) < 1e-12, "{p_in} {expected}");
        assert!(rel(p_in, 960.0) < 3e-4);
    }

    #[test]
    fn losses_by_hand() {
        let o = op();
        let w = o.waveforms().unwrap();
        let l = o
            .losses(
                &[fet(), fet(), fet(), fet()],
                &[diode(), diode(), diode(), diode()],
                &[25.0; 8],
            )
            .unwrap();
        for k in 0..4 {
            assert!(rel(l.primary[k].conduction, w.i_switch_rms.powi(2) * 0.05) < 1e-12);
        }
        // E_off scaled linearly at I_p/n = 5.5 A (leading) and I_0/n (lagging), 400 V; no
        // C_oss, so no turn-on loss: P = f·5 µJ·I/15 A.
        let lead = 1e5 * 5e-6 * 5.5 / 15.0;
        let lag = 1e5 * 5e-6 * (18.173_913 / 4.0) / 15.0;
        assert!(rel(l.primary[0].switching, lead) < 1e-12);
        assert!(rel(l.primary[1].switching, lead) < 1e-12);
        assert!(rel(l.primary[2].switching, lag) < 1e-7);
        assert!(rel(l.primary[3].switching, lag) < 1e-7);
        // Rectifier: 0.7 V·10 A + 10 mΩ·I_rms²; E_rec = 20 µJ·(I_0/20 A)·(100 V/100 V).
        let cond = 0.7 * 10.0 + 0.01 * w.i_rectifier_rms.powi(2);
        let rec = 1e5 * 20e-6 * 18.173_913 / 20.0;
        for k in 0..4 {
            assert!(rel(l.rectifier[k].conduction, cond) < 1e-12);
            assert!(rel(l.rectifier[k].switching, rec) < 1e-7);
        }
        assert!(rel(l.total(), l.devices().iter().map(Losses::total).sum()) < 1e-15);
        // Synchronous rectifier: R_DS(on)·I_rms² only.
        let sr = synchronous_rectifier(&fet());
        let l = o
            .losses(
                &[fet(), fet(), fet(), fet()],
                &[sr.clone(), sr.clone(), sr.clone(), sr],
                &[125.0; 8],
            )
            .unwrap();
        let r125 = 0.05 * (1.0 + 0.01 * 100.0);
        assert!(rel(l.rectifier[0].conduction, r125 * w.i_rectifier_rms.powi(2)) < 1e-12);
        assert_eq!(l.rectifier[0].switching, 0.0);
    }

    /// ZVS boundary of the lagging leg: ½·L_lk·(I_0/n)² = C_oss·V_in² at
    /// C_oss = L_lk·(I_0/n)²/(2·V_in²). Below it the residual voltage is
    /// V_in − (I_0/n)·√(L_lk/(2·C_oss)) and the turn-on loss f·C_oss·V_r².
    #[test]
    fn zvs_condition_and_partial_zvs() {
        let i_lag = 18.173_913_043_478_26 / 4.0;
        let c_crit = 5e-6 * i_lag * i_lag / (2.0 * 400.0 * 400.0);
        let below = FullBridgeOperatingPoint {
            c_oss: 0.99 * c_crit,
            ..op()
        };
        let w = below.waveforms().unwrap();
        assert!(w.zvs_lagging && w.zvs_leading, "{w:?}");
        // At the boundary the stored energy equals C_oss·V_in².
        assert!(rel(w.e_zvs_lagging, c_crit * 400.0 * 400.0) < 1e-12);
        let c = 2.0 * c_crit;
        let above = FullBridgeOperatingPoint { c_oss: c, ..op() };
        let w = above.waveforms().unwrap();
        assert!(!w.zvs_lagging);
        // The leading leg has the reflected output inductor: n²·L_o = 499.2 µH.
        assert!(w.zvs_leading);
        let v_r = 400.0 - i_lag * (5e-6 / (2.0 * c)).sqrt();
        assert!(rel(w.v_residual_lagging, v_r) < 1e-9);
        // ΔV = V_in/√2 at twice the critical capacitance.
        assert!(rel(v_r, 400.0 * (1.0 - std::f64::consts::FRAC_1_SQRT_2)) < 1e-9);
        let l = above
            .losses(
                &[fet(), fet(), fet(), fet()],
                &[diode(), diode(), diode(), diode()],
                &[25.0; 8],
            )
            .unwrap();
        let e_off = 5e-6 * i_lag / 15.0;
        assert!(rel(l.primary[2].switching, 1e5 * (e_off + c * v_r * v_r)) < 1e-9);
        // Leading-leg boundary: ½·(L_lk + n²·L_o)·(I_p/n)² = C·V_in².
        let l_lead = 5e-6 + 16.0 * 31.2e-6;
        let c_lead = l_lead * 5.5 * 5.5 / (2.0 * 400.0 * 400.0);
        let w = FullBridgeOperatingPoint {
            c_oss: 1.01 * c_lead,
            ..op()
        }
        .waveforms()
        .unwrap();
        assert!(!w.zvs_leading && w.v_residual_leading > 0.0);
        let w = FullBridgeOperatingPoint {
            c_oss: 0.99 * c_lead,
            ..op()
        }
        .waveforms()
        .unwrap();
        assert!(w.zvs_leading);
        // No leakage: the lagging leg turns on hard, at the full V_in.
        let w = FullBridgeOperatingPoint {
            l_lk: 0.0,
            c_oss: 1e-10,
            ..op()
        }
        .waveforms()
        .unwrap();
        assert!(!w.zvs_lagging);
        assert_eq!(w.v_residual_lagging, 400.0);
    }

    #[test]
    fn rejects_invalid_points() {
        let bad = [
            FullBridgeOperatingPoint { v_in: 0.0, ..op() },
            FullBridgeOperatingPoint {
                v_out: f64::NAN,
                ..op()
            },
            FullBridgeOperatingPoint { n: -1.0, ..op() },
            FullBridgeOperatingPoint {
                l_lk: -1e-6,
                ..op()
            },
            FullBridgeOperatingPoint {
                c_oss: f64::INFINITY,
                ..op()
            },
            FullBridgeOperatingPoint {
                i_out: -1.0,
                ..op()
            },
            // n·V_out ≥ V_in.
            FullBridgeOperatingPoint {
                v_out: 100.0,
                ..op()
            },
            // DCM: ΔI > 2·I_out.
            FullBridgeOperatingPoint { i_out: 1.0, ..op() },
            // Duty-cycle loss beyond D = 1.
            FullBridgeOperatingPoint { l_lk: 1e-3, ..op() },
        ];
        for o in bad {
            assert!(
                matches!(o.validate(), Err(Error::InvalidParameter(_))),
                "{o:?}"
            );
        }
        // No load, no ripple: no commutation at all.
        let w = FullBridgeOperatingPoint {
            i_out: 0.0,
            i_ripple: 0.0,
            ..op()
        }
        .waveforms()
        .unwrap();
        assert_eq!((w.duty_loss, w.i_primary_rms), (0.0, 0.0));
    }

    #[test]
    fn coupled_matches_the_fixed_point() {
        let o = op();
        let p = [fet(), fet(), fet(), fet()];
        let d = [diode(), diode(), diode(), diode()];
        let r = o
            .losses_coupled(&p, &d, &[5.0; 8], 40.0, &FixedPointOptions::default())
            .unwrap();
        for (k, l) in r.losses.devices().iter().enumerate() {
            assert!((40.0 + 5.0 * l.total() - r.t_j[k]).abs() < 1e-4, "{k}");
        }
        assert!(r.t_j[0] > 40.0);
        assert!(o
            .losses_coupled(
                &p,
                &d,
                &[5.0; 7]
                    .iter()
                    .chain(&[-1.0])
                    .copied()
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap(),
                40.0,
                &FixedPointOptions::default()
            )
            .is_err());
    }
}
