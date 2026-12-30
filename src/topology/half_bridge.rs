//! Synchronous DC-DC half bridge (bidirectional phase leg) in continuous conduction mode
//! (simulation mode 1).
//!
//! # Circuit
//!
//! A MOSFET phase leg: the high-side switch (HS) connects the DC rail V_dc to the switch node,
//! the low-side switch (LS) connects the switch node to 0. An inductor connects the switch node
//! to an output held at V_out (voltage source, battery or DC link). The average inductor
//! current `I = i_l_avg` is **signed**, positive from the switch node towards the output:
//!
//! - `I > 0`: buck mode, power flows from V_dc to the output;
//! - `I < 0`: boost mode, power flows from the output back to V_dc.
//!
//! Both switches are driven complementarily (dead time neglected) and conduct in both
//! directions through their channels, so the leg stays in CCM for any sign of `I` and any
//! ripple, including a current that changes sign within the period.
//!
//! # Derivation of the device currents
//!
//! 1. **Duty.** Volt-second balance on the inductor with ideal switches:
//!    `D·(V_dc − V_out) = (1 − D)·V_out`, so `D = V_out / V_dc` for both signs of `I`
//!    (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2,
//!    inductor volt-second balance).
//! 2. **Inductor current.** During the HS on-time `D·T` the inductor sees
//!    `V_dc − V_out > 0`, so the current rises linearly by the peak-to-peak ripple ΔI from the
//!    valley `I_v = I − ΔI/2` to the peak `I_p = I + ΔI/2`, and falls back during `(1 − D)·T`.
//!    This holds for both signs of `I`.
//! 3. **RMS currents.** The HS carries the inductor current during `D·T`, the LS during
//!    `(1 − D)·T`. A linear ramp from `I − ΔI/2` to `I + ΔI/2` has the mean square
//!    `I² + ΔI²/12` (Erickson & Maksimović, app. A, RMS of a ramp on a pedestal), so
//!
//!    `I_rms,HS² = D·(I² + ΔI²/12)`, `I_rms,LS² = (1 − D)·(I² + ΔI²/12)`,
//!
//!    independent of the sign of `I`. Their sum is the inductor mean square (energy balance of
//!    the I²R split).
//! 4. **Average currents** (drain-to-source direction of each switch). The HS drain is at V_dc
//!    and its drain-source current during the on-time is `+i_L`; the LS drain is the switch
//!    node and its drain-source current during the off-time is `−i_L`. The mean of a ramp is
//!    its midpoint `I`, so
//!
//!    `I_avg,HS = D·I`, `I_avg,LS = −(1 − D)·I`.
//!
//!    `I_avg,HS` is the average current drawn from V_dc (negative in boost mode, power flows
//!    into V_dc). In buck mode the LS average is negative: it conducts from source to drain.
//!
//! # Switching losses
//!
//! The commutation currents are `I_p` at the end of the HS on-time and `I_v` at the end of the
//! LS on-time. The symmetric hard/soft rule of a phase leg ([`HardSwitchedCurrents`],
//! table in [`super::commutation`]) decides per event which switch commutates against V_dc:
//! for `I_v, I_p > 0` only the HS switches hard (E_on at `I_v`, E_off at `I_p`), for
//! `I_v, I_p < 0` only the LS (E_on at `|I_p|`, E_off at `|I_v|`), and a current that changes
//! sign within the period splits the events between the switches. The rule is symmetric under
//! swapping HS and LS together with `I → −I` and `D → 1 − D`.
//!
//! Energies scale linearly from the datasheet point:
//! `P_sw = f_sw · (E_on,ref·I_on + E_off,ref·I_off) / I_ref · V_dc / V_ref` per switch.
//!
//! Reference cases: `tests/reference/topology/half-bridge-dcdc-d05` (buck mode, D = 0.5) and
//! `tests/reference/topology/half-bridge-dcdc-reverse` (boost mode, mirror of the buck case
//! `topology/buck-48v-12v-20a-si`); their READMEs contain the same derivation and hand values.
//!
//! Outside this model: dead-time conduction of the body diodes, output-capacitance energies,
//! reverse recovery and DCM (a synchronous leg cannot enter DCM).

use serde::{Deserialize, Serialize};

use super::commutation::HardSwitchedCurrents;
use crate::coupling::FixedPointOptions;
use crate::losses::{Losses, MosfetParams, TurnOnBasis};
use crate::thermal::{SharedHeatsink, SharedHeatsinkTemperatures};
use crate::{Error, Result};

/// Operating point of a synchronous DC-DC half bridge in CCM (see the module documentation
/// for the circuit and the sign convention).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfBridgeOperatingPoint {
    /// DC-rail voltage V_dc in V (finite, > 0). Both switches block this voltage.
    pub v_dc: f64,
    /// Output-side voltage V_out in V (finite, 0 < v_out < v_dc).
    pub v_out: f64,
    /// Signed average inductor current I in A (finite). Positive from the switch node to the
    /// output (buck mode), negative from the output into the leg (boost mode).
    pub i_l_avg: f64,
    /// Peak-to-peak inductor ripple current ΔI in A (finite, ≥ 0).
    pub i_ripple: f64,
    /// Switching frequency f_sw in Hz (finite, > 0).
    pub f_sw: f64,
}

/// Currents and losses of one switch of the half bridge.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct HalfBridgeSwitch {
    /// RMS current through the switch in A (≥ 0).
    pub i_rms: f64,
    /// Average drain-to-source current in A (signed): `D·I` for the high side,
    /// `−(1 − D)·I` for the low side.
    pub i_avg: f64,
    /// Conduction and switching loss in W.
    pub losses: Losses,
}

/// Loss result of a synchronous DC-DC half bridge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalfBridgeLosses {
    /// Duty cycle D of the high side (dimensionless, 0 < D < 1).
    pub duty: f64,
    /// High-side switch (V_dc to switch node).
    pub high_side: HalfBridgeSwitch,
    /// Low-side switch (switch node to 0).
    pub low_side: HalfBridgeSwitch,
}

impl HalfBridgeLosses {
    /// Total loss of both switches in W.
    pub fn total(&self) -> f64 {
        self.high_side.losses.total() + self.low_side.losses.total()
    }
}

/// Result of a coupled electro-thermal half-bridge calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HalfBridgeThermalResult {
    /// Losses at the junction temperatures below.
    pub losses: HalfBridgeLosses,
    /// Junction temperature of the high-side switch in °C.
    pub t_j_high_side: f64,
    /// Junction temperature of the low-side switch in °C.
    pub t_j_low_side: f64,
}

impl HalfBridgeOperatingPoint {
    /// Checks the operating point: all fields finite, `0 < v_out < v_dc` (V), `f_sw > 0` (Hz),
    /// `i_ripple ≥ 0` (A); `i_l_avg` (A) may have any sign. Returns
    /// [`Error::InvalidParameter`] otherwise.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("v_dc", self.v_dc),
            ("v_out", self.v_out),
            ("i_l_avg", self.i_l_avg),
            ("i_ripple", self.i_ripple),
            ("f_sw", self.f_sw),
        ];
        if let Some((name, x)) = fields.iter().find(|(_, x)| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "half-bridge operating point: {name} = {x} must be finite"
            )));
        }
        if !(self.v_dc > 0.0 && self.v_out > 0.0 && self.v_out < self.v_dc) {
            return Err(Error::InvalidParameter(format!(
                "half-bridge operating point: need 0 < v_out < v_dc, got v_out = {} V, \
                 v_dc = {} V",
                self.v_out, self.v_dc
            )));
        }
        if self.f_sw <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "half-bridge operating point: need f_sw > 0, got {} Hz",
                self.f_sw
            )));
        }
        if self.i_ripple < 0.0 {
            return Err(Error::InvalidParameter(format!(
                "half-bridge operating point: need i_ripple ≥ 0, got {} A",
                self.i_ripple
            )));
        }
        Ok(())
    }

    /// High-side duty cycle D = V_out / V_dc (dimensionless; lossless volt-second balance).
    pub fn duty(&self) -> f64 {
        self.v_out / self.v_dc
    }

    /// Commutation currents in A: (valley `I − ΔI/2` at the HS turn-on, peak `I + ΔI/2` at the
    /// HS turn-off), signed like `i_l_avg`.
    pub fn commutation_currents(&self) -> (f64, f64) {
        let half = self.i_ripple / 2.0;
        (self.i_l_avg - half, self.i_l_avg + half)
    }

    /// RMS currents in A of (high-side, low-side) switch:
    /// `I_rms,HS² = D·(I² + ΔI²/12)`, `I_rms,LS² = (1 − D)·(I² + ΔI²/12)` (module docs, step 3).
    pub fn switch_rms_currents(&self) -> (f64, f64) {
        let d = self.duty();
        let i2 = self.i_l_avg * self.i_l_avg + self.i_ripple * self.i_ripple / 12.0;
        ((d * i2).sqrt(), ((1.0 - d) * i2).sqrt())
    }

    /// Average drain-to-source currents in A of (high-side, low-side) switch:
    /// `(D·I, −(1 − D)·I)` (module docs, step 4).
    pub fn switch_avg_currents(&self) -> (f64, f64) {
        let d = self.duty();
        (d * self.i_l_avg, -(1.0 - d) * self.i_l_avg)
    }

    /// Losses at the given junction temperatures (high side, low side) in °C.
    ///
    /// Conduction: `I_rms² · R_DS(on)(T_j)`; switching: [`HardSwitchedCurrents`] at the
    /// commutation currents with V_dc (module documentation).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]), invalid
    /// MOSFET parameters ([`MosfetParams::validate`]), a junction temperature that is not
    /// finite or not above −273.15 °C, a negative R_DS(on) at that temperature
    /// ([`MosfetParams::r_ds_on_checked`]) or a non-finite result (overflow). Never NaN.
    pub fn losses(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        t_j: (f64, f64),
    ) -> Result<HalfBridgeLosses> {
        self.validate()?;
        check_switches(hs, ls, t_j)?;
        let (i_rms_hs, i_rms_ls) = self.switch_rms_currents();
        let (i_avg_hs, i_avg_ls) = self.switch_avg_currents();
        let (i_valley, i_peak) = self.commutation_currents();
        let (sw_hs, sw_ls) = HardSwitchedCurrents::from_commutation_currents(i_valley, i_peak)?
            .mosfet_switching_losses(hs, ls, self.v_dc, self.f_sw, t_j)?;
        let res = HalfBridgeLosses {
            duty: self.duty(),
            high_side: HalfBridgeSwitch {
                i_rms: i_rms_hs,
                i_avg: i_avg_hs,
                losses: Losses {
                    conduction: hs.conduction_loss(i_rms_hs, t_j.0),
                    switching: sw_hs,
                },
            },
            low_side: HalfBridgeSwitch {
                i_rms: i_rms_ls,
                i_avg: i_avg_ls,
                losses: Losses {
                    conduction: ls.conduction_loss(i_rms_ls, t_j.1),
                    switching: sw_ls,
                },
            },
        };
        let all = [
            res.high_side.i_rms,
            res.high_side.i_avg,
            res.high_side.losses.conduction,
            res.high_side.losses.switching,
            res.low_side.i_rms,
            res.low_side.i_avg,
            res.low_side.losses.conduction,
            res.low_side.losses.switching,
        ];
        if all.iter().all(|x| x.is_finite()) {
            Ok(res)
        } else {
            Err(Error::InvalidParameter(format!(
                "half-bridge losses are not finite (overflow) for {self:?}: {res:?}"
            )))
        }
    }

    /// How the turn-on energies of (high side, low side) fit the freewheeling device; `None` for a switch
    /// without a hard turn-on ([`HardSwitchedCurrents::turn_on_basis`]). Errors as [`Self::validate`].
    pub fn turn_on_basis(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
    ) -> Result<(Option<TurnOnBasis>, Option<TurnOnBasis>)> {
        self.validate()?;
        let (i_valley, i_peak) = self.commutation_currents();
        let i = HardSwitchedCurrents::from_commutation_currents(i_valley, i_peak)?;
        Ok(i.turn_on_basis(hs, ls))
    }

    /// Losses and junction temperatures with electro-thermal coupling.
    ///
    /// Each switch has its own thermal path to ambient (`r_th_ja` = (high side, low side) in
    /// K/W, finite and ≥ 0), ambient temperature `t_ambient` in °C. The junction temperature of
    /// each switch solves `T_j = T_a + R_th,ja · P(T_j)` by fixed-point iteration
    /// ([`crate::coupling::solve_junction_temperature`], stop at 1e-6 K, as for the buck).
    /// Only the conduction loss depends on T_j (linear R_DS(on) temperature coefficient).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for the input errors of [`Self::losses`], an invalid thermal
    /// resistance or ambient temperature; [`Error::NoConvergence`] for thermal runaway. An
    /// error of [`Self::losses`] inside the iteration (e.g. R_DS(on) turning negative at an
    /// iterate) becomes a NaN loss there and is therefore also reported as
    /// [`Error::NoConvergence`].
    pub fn losses_coupled(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        r_th_ja: (f64, f64),
        t_ambient: f64,
    ) -> Result<HalfBridgeThermalResult> {
        use crate::coupling::{check_thermal_inputs, solve_junction_temperature};
        self.validate()?;
        check_thermal_inputs(r_th_ja.0, t_ambient)?;
        check_thermal_inputs(r_th_ja.1, t_ambient)?;
        check_switches(hs, ls, (t_ambient, t_ambient))?;
        // The losses are separable per switch: the HS loss depends only on the HS junction
        // temperature and vice versa (no shared thermal path, switching loss at the
        // T_j of the switch itself). Holding the other switch at 25 °C while solving one is therefore exact; it
        // would not be with a shared heat sink or a temperature-dependent cross term.
        let hs_res = solve_junction_temperature(
            |t| {
                self.losses(hs, ls, (t, 25.0))
                    .map(|l| l.high_side.losses.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.0,
            t_ambient,
            1e-6,
            500,
        )?;
        let ls_res = solve_junction_temperature(
            |t| {
                self.losses(hs, ls, (25.0, t))
                    .map(|l| l.low_side.losses.total())
                    .unwrap_or(f64::NAN)
            },
            r_th_ja.1,
            t_ambient,
            1e-6,
            500,
        )?;
        let losses = self.losses(hs, ls, (hs_res.t_j, ls_res.t_j))?;
        Ok(HalfBridgeThermalResult {
            losses,
            t_j_high_side: hs_res.t_j,
            t_j_low_side: ls_res.t_j,
        })
    }
}

/// Result of [`HalfBridgeOperatingPoint::losses_coupled_shared_heatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HalfBridgeSharedHeatsinkResult {
    /// Losses in W, evaluated at the junction temperatures of the final iterate (within the
    /// iteration tolerance of `temperatures.t_j`).
    pub losses: HalfBridgeLosses,
    /// Junction, case and heat-sink temperatures in °C at the steady state; device 0 is the
    /// high side, device 1 the low side.
    pub temperatures: SharedHeatsinkTemperatures,
    /// Number of fixed-point iterations.
    pub iterations: usize,
}

impl HalfBridgeOperatingPoint {
    /// Signed power at the output-side port `P_out = V_out · I` in W, with the sign convention
    /// of `i_l_avg` (module docs):
    ///
    /// - `P_out > 0` (buck mode): power flows from V_dc to the output; P_out is the delivered
    ///   power and the DC rail supplies `P_out + P_loss`;
    /// - `P_out < 0` (boost mode): power flows from the output port into V_dc; `|P_out|` is
    ///   the input power and the DC rail receives `|P_out| − P_loss`.
    ///
    /// The inductor is ideal and the duty is the lossless D = V_out/V_dc (module docs, step 1),
    /// so the port power is the mean of `v_out · i_L` = V_out · I (the ripple averages out).
    /// [`super::efficiency`] takes this signed value.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point ([`Self::validate`]) or a
    /// non-finite product (overflow).
    pub fn p_out(&self) -> Result<f64> {
        self.validate()?;
        super::finite_power("half-bridge p_out", self.v_out * self.i_l_avg)
    }

    /// Losses and junction temperatures of both switches on one shared heat sink.
    ///
    /// `heatsink` holds exactly two devices: index 0 is the high side, index 1 the low side.
    /// Steady state of the [`SharedHeatsink`] network (series/parallel reduction):
    ///
    /// ```text
    /// T_s   = T_a + R_th,sa · (P_HS + P_LS)
    /// T_j,k = T_s + (R_th,jc,k + R_th,cs,k) · P_k(T_j,k)
    /// ```
    ///
    /// Each switch's loss is evaluated at its own junction temperature with [`Self::losses`];
    /// the coupled fixed point is solved by [`SharedHeatsink::solve_coupled`] with `options`
    /// from ambient `t_ambient` in °C. Unlike [`Self::losses_coupled`], the switches are
    /// coupled through the sink temperature, so both are iterated together.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for the input errors of [`Self::losses`], an invalid heat
    /// sink ([`SharedHeatsink::validate`]), an invalid ambient temperature or a device count
    /// other than 2; [`Error::ThermalRunaway`] or [`Error::NoConvergence`] from the fixed point.
    pub fn losses_coupled_shared_heatsink(
        &self,
        hs: &MosfetParams,
        ls: &MosfetParams,
        heatsink: &SharedHeatsink,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<HalfBridgeSharedHeatsinkResult> {
        self.validate()?;
        check_switches(hs, ls, (t_ambient, t_ambient))?;
        super::check_two_devices("half bridge", heatsink)?;
        let (temperatures, res) = heatsink.solve_coupled(
            |t_j| {
                let l = self.losses(hs, ls, (t_j[0], t_j[1]))?;
                Ok(vec![l.high_side.losses.total(), l.low_side.losses.total()])
            },
            t_ambient,
            options,
        )?;
        let losses = self.losses(hs, ls, (res.t_j[0], res.t_j[1]))?;
        Ok(HalfBridgeSharedHeatsinkResult {
            losses,
            temperatures,
            iterations: res.iterations,
        })
    }
}

/// Validates both switches and their junction temperatures (°C).
fn check_switches(hs: &MosfetParams, ls: &MosfetParams, t_j: (f64, f64)) -> Result<()> {
    fn tag(side: &'static str) -> impl Fn(Error) -> Error {
        move |e| match e {
            Error::InvalidParameter(m) => Error::InvalidParameter(format!("{side} switch: {m}")),
            other => other,
        }
    }
    hs.validate().map_err(tag("high-side"))?;
    ls.validate().map_err(tag("low-side"))?;
    hs.r_ds_on_checked(t_j.0).map_err(tag("high-side"))?;
    ls.r_ds_on_checked(t_j.1).map_err(tag("low-side"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tol: f64) {
        assert!((got - want).abs() <= tol, "got {got}, want {want}");
    }

    /// Generic `example-si-100v` part: R_25 = 4 mΩ, α = 0.007 1/K, E_on = 60 µJ,
    /// E_off = 40 µJ at 50 A / 50 V.
    fn si() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 4e-3,
            r_ds_on_tc: 0.007,
            e_on_ref: 60e-6,
            e_off_ref: 40e-6,
            i_ref: 50.0,
            v_ref: 50.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    /// A deliberately different part, so that a HS ↔ LS mirror test notices a mix-up.
    fn other() -> MosfetParams {
        MosfetParams {
            r_ds_on_25: 9e-3,
            r_ds_on_tc: 0.003,
            e_on_ref: 25e-6,
            e_off_ref: 70e-6,
            i_ref: 30.0,
            v_ref: 60.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    fn op(v_dc: f64, v_out: f64, i: f64, di: f64, f_sw: f64) -> HalfBridgeOperatingPoint {
        HalfBridgeOperatingPoint {
            v_dc,
            v_out,
            i_l_avg: i,
            i_ripple: di,
            f_sw,
        }
    }

    #[test]
    fn rms_and_average_currents_by_hand() {
        // 48 V → 12 V, D = 0.25, I = −20 A, ΔI = 4 A:
        // I_L,rms² = 400 + 16/12 = 401.3333 A²; HS 100.3333 A², LS 301 A².
        // Averages: HS 0.25 · (−20) = −5 A, LS −0.75 · (−20) = +15 A.
        let o = op(48.0, 12.0, -20.0, 4.0, 200e3);
        let (hs, ls) = o.switch_rms_currents();
        close(hs * hs, 301.0 / 3.0, 1e-12);
        close(ls * ls, 301.0, 1e-12);
        let (a_hs, a_ls) = o.switch_avg_currents();
        close(a_hs, -5.0, 1e-15);
        close(a_ls, 15.0, 1e-15);
        // Energy balance: Σ I_rms² = I_L,rms².
        close(hs * hs + ls * ls, 400.0 + 16.0 / 12.0, 1e-12);
        // Average current drawn from V_dc times V_dc equals the output power V_out · I.
        close(o.v_dc * a_hs, o.v_out * o.i_l_avg, 1e-12);
    }

    #[test]
    fn rms_limits() {
        // ΔI = 0: I_rms = |I|·√D and |I|·√(1 − D). 100 V → 64 V: D = 0.64, √D = 0.8, √(1−D) = 0.6.
        let (hs, ls) = op(100.0, 64.0, -10.0, 0.0, 1e5).switch_rms_currents();
        close(hs, 8.0, 1e-12);
        close(ls, 6.0, 1e-12);
        // I = 0, ΔI = 6 A: I_L,rms² = 36/12 = 3 A², D = 0.5 → 1.5 A² each.
        let (hs, ls) = op(100.0, 50.0, 0.0, 6.0, 1e5).switch_rms_currents();
        close(hs * hs, 1.5, 1e-12);
        close(ls * ls, 1.5, 1e-12);
        // D → 0 and D → 1: the current moves entirely to one switch.
        let (hs, ls) = op(1.0, 1e-9, 10.0, 0.0, 1e5).switch_rms_currents();
        close(hs, 10.0 * 1e-9f64.sqrt(), 1e-15);
        close(ls, 10.0, 1e-8);
        let (hs, ls) = op(1.0, 1.0 - 1e-9, 10.0, 0.0, 1e5).switch_rms_currents();
        close(hs, 10.0, 1e-8);
        assert!(ls < 1e-3);
    }

    #[test]
    fn buck_mode_high_side_switches_hard() {
        // 48 V → 12 V, I = +20 A, ΔI = 4 A, 200 kHz: valley 18 A, peak 22 A.
        // HS: 200e3 · (60 µJ · 18 + 40 µJ · 22)/50 · 48/50 = 200e3 · 39.2 µJ · 0.96 = 7.5264 W.
        let l = op(48.0, 12.0, 20.0, 4.0, 200e3)
            .losses(&si(), &si(), (25.0, 25.0))
            .unwrap();
        close(l.high_side.losses.switching, 7.5264, 1e-12);
        assert_eq!(l.low_side.losses.switching, 0.0);
        // Conduction at 25 °C: HS 100.3333 A² · 4 mΩ = 0.401333 W, LS 301 A² · 4 mΩ = 1.204 W.
        close(l.high_side.losses.conduction, 0.4013333333333333, 1e-12);
        close(l.low_side.losses.conduction, 1.204, 1e-12);
        close(l.duty, 0.25, 0.0);
    }

    #[test]
    fn boost_mode_low_side_switches_hard() {
        // 48 V → 12 V, I = −20 A, ΔI = 4 A: valley −22 A (LS hard turn-off),
        // peak −18 A (LS hard turn-on). LS: 200e3 · (60 µJ · 18 + 40 µJ · 22)/50 · 48/50
        // = 7.5264 W; HS soft.
        let l = op(48.0, 12.0, -20.0, 4.0, 200e3)
            .losses(&si(), &si(), (25.0, 25.0))
            .unwrap();
        assert_eq!(l.high_side.losses.switching, 0.0);
        close(l.low_side.losses.switching, 7.5264, 1e-12);
    }

    #[test]
    fn current_crossing_zero_splits_switching_between_switches() {
        // 50 V → 25 V, I = −1 A, ΔI = 6 A, 100 kHz: valley −4 A, peak +2 A.
        // HS: hard turn-off at 2 A: 100e3 · 40 µJ · 2/50 = 0.16 W; HS turn-on is ZVS.
        // LS: hard turn-off at 4 A: 100e3 · 40 µJ · 4/50 = 0.32 W; LS turn-on is ZVS.
        let l = op(50.0, 25.0, -1.0, 6.0, 100e3)
            .losses(&si(), &si(), (25.0, 25.0))
            .unwrap();
        close(l.high_side.losses.switching, 0.16, 1e-12);
        close(l.low_side.losses.switching, 0.32, 1e-12);
    }

    #[test]
    fn zero_current_and_ripple_gives_zero_loss() {
        let l = op(48.0, 12.0, 0.0, 0.0, 200e3)
            .losses(&si(), &si(), (25.0, 25.0))
            .unwrap();
        assert_eq!(l.total(), 0.0);
    }

    #[test]
    fn mirror_at_half_duty_swaps_losses() {
        // At D = 0.5, i_l_avg → −i_l_avg with HS ↔ LS swapped maps the circuit onto itself
        // (module docs), so every per-switch quantity swaps, the signed average currents
        // (drain-to-source) included: D·I of the HS equals −(1 − D)·(−I) of the mirrored LS.
        for (i, di) in [(20.0, 8.0), (3.0, 10.0), (-7.0, 2.0), (0.0, 4.0)] {
            let a = op(400.0, 200.0, i, di, 50e3)
                .losses(&si(), &other(), (60.0, 90.0))
                .unwrap();
            let b = op(400.0, 200.0, -i, di, 50e3)
                .losses(&other(), &si(), (90.0, 60.0))
                .unwrap();
            assert_eq!(a.high_side.losses, b.low_side.losses);
            assert_eq!(a.low_side.losses, b.high_side.losses);
            assert_eq!(a.high_side.i_rms, b.low_side.i_rms);
            assert_eq!(a.high_side.i_avg, b.low_side.i_avg);
            assert_eq!(a.low_side.i_avg, b.high_side.i_avg);
        }
    }

    #[test]
    fn mirror_at_any_duty_swaps_losses() {
        // General mirror: D → 1 − D (V_out → V_dc − V_out), I → −I, HS ↔ LS.
        let a = op(48.0, 12.0, 15.0, 9.0, 200e3)
            .losses(&si(), &other(), (40.0, 70.0))
            .unwrap();
        let b = op(48.0, 36.0, -15.0, 9.0, 200e3)
            .losses(&other(), &si(), (70.0, 40.0))
            .unwrap();
        close(
            a.high_side.losses.switching,
            b.low_side.losses.switching,
            1e-12,
        );
        close(
            a.low_side.losses.switching,
            b.high_side.losses.switching,
            1e-12,
        );
        close(
            a.high_side.losses.conduction,
            b.low_side.losses.conduction,
            1e-12,
        );
        close(
            a.low_side.losses.conduction,
            b.high_side.losses.conduction,
            1e-12,
        );
        // Currents: RMS swaps (D·i² ↔ (1 − D')·i² with D' = 1 − D), and the signed averages
        // swap: HS D·I = 0.25 · 15 = 3.75 A equals LS −(1 − 0.75)·(−15) = 3.75 A.
        close(a.high_side.i_rms, b.low_side.i_rms, 1e-12);
        close(a.low_side.i_rms, b.high_side.i_rms, 1e-12);
        close(a.high_side.i_avg, 3.75, 1e-15);
        close(a.high_side.i_avg, b.low_side.i_avg, 1e-12);
        close(a.low_side.i_avg, b.high_side.i_avg, 1e-12);
    }

    #[test]
    fn coupled_d05_by_hand() {
        // topology/half-bridge-dcdc-d05 README: 800 V → 400 V, I = 20 A, ΔI = 8 A, 50 kHz,
        // example-sic-1200v, R_th,ja = 1.35 K/W, T_a = 40 °C.
        // HS: T_j = (40 + 1.35·(14.5 + 5.066667·0.9))/(1 − 0.02736) = 67.579988 °C.
        // LS: T_j = (40 + 1.35·5.066667·0.9)/(1 − 0.02736) = 47.454351 °C.
        let sic = MosfetParams {
            r_ds_on_25: 25e-3,
            r_ds_on_tc: 0.004,
            e_on_ref: 500e-6,
            e_off_ref: 150e-6,
            i_ref: 40.0,
            v_ref: 800.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        };
        let r = op(800.0, 400.0, 20.0, 8.0, 50e3)
            .losses_coupled(&sic, &sic, (1.35, 1.35), 40.0)
            .unwrap();
        let p_c0 = (400.0 + 64.0 / 12.0) / 2.0 * 0.025;
        let k = 1.35 * p_c0 * 0.004;
        let t_hs = (40.0 + 1.35 * (14.5 + p_c0 * 0.9)) / (1.0 - k);
        let t_ls = (40.0 + 1.35 * p_c0 * 0.9) / (1.0 - k);
        close(r.t_j_high_side, t_hs, 1e-5);
        close(r.t_j_low_side, t_ls, 1e-5);
        close(r.losses.high_side.losses.switching, 14.5, 1e-12);
        assert_eq!(r.losses.low_side.losses.switching, 0.0);
    }

    #[test]
    fn invalid_inputs_are_errors() {
        let good = op(48.0, 12.0, -20.0, 4.0, 200e3);
        for bad in [
            op(12.0, 24.0, 1.0, 0.0, 1e3),
            op(48.0, 48.0, 1.0, 0.0, 1e3),
            op(48.0, 0.0, 1.0, 0.0, 1e3),
            op(48.0, 12.0, 1.0, -1.0, 1e3),
            op(48.0, 12.0, 1.0, 0.0, 0.0),
            op(48.0, 12.0, f64::NAN, 0.0, 1e3),
            op(f64::INFINITY, 12.0, 1.0, 0.0, 1e3),
        ] {
            assert!(
                matches!(
                    bad.losses(&si(), &si(), (25.0, 25.0)),
                    Err(Error::InvalidParameter(_))
                ),
                "{bad:?}"
            );
        }
        let bad_fet = MosfetParams { i_ref: 0.0, ..si() };
        assert!(good.losses(&bad_fet, &si(), (25.0, 25.0)).is_err());
        assert!(good.losses(&si(), &bad_fet, (25.0, 25.0)).is_err());
        assert!(good.losses(&si(), &si(), (f64::NAN, 25.0)).is_err());
        assert!(good.losses(&si(), &si(), (25.0, -273.15)).is_err());
        // Finite but overflowing input gives an error, not inf.
        let huge = op(1e308, 1e307, -1e300, 0.0, 1e3);
        assert!(huge.losses(&si(), &si(), (25.0, 25.0)).is_err());
        for (r, t_a) in [
            ((-1.0, 1.0), 40.0),
            ((1.0, f64::NAN), 40.0),
            ((1.0, 1.0), -300.0),
        ] {
            assert!(
                matches!(
                    good.losses_coupled(&si(), &si(), r, t_a),
                    Err(Error::InvalidParameter(_))
                ),
                "{r:?} {t_a}"
            );
        }
    }

    #[test]
    fn runaway_is_no_convergence() {
        // LS loop gain R·P_c0·α = 1000 · 1.204 · 0.007 = 8.4 > 1 (P_c0 = 301 A² · 4 mΩ).
        let r = op(48.0, 12.0, -20.0, 4.0, 200e3).losses_coupled(&si(), &si(), (1.0, 1000.0), 40.0);
        assert!(matches!(r, Err(Error::NoConvergence { .. })), "{r:?}");
    }
}
