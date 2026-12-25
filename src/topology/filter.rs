//! Output filters and magnetizing inductance from ripple targets (jouleon-core #4, part 3).
//!
//! Methods on the operating points of [`super::buck`], [`super::boost`], [`super::push_pull`],
//! [`super::full_bridge`] and [`super::flyback`] that compute the L or C a model needs from the
//! ripple a designer specifies, and the inverse.
//!
//! # Output capacitor current and ESR
//!
//! `output_capacitor_current` of the same operating points returns the capacitor current
//! itself ([`CapacitorCurrent`]): its RMS value in A, the loss in an equivalent series
//! resistance and the voltage ripple with that resistance. Closed forms (Erickson &
//! Maksimović, 3rd ed., app. A): `ΔI/√12` for the buck, push-pull and full bridge (without
//! leakage), `√(I_rect,rms² − I_out²)` for the boost and flyback.
//!
//! # Output capacitance from the voltage ripple
//!
//! The output capacitor carries the AC part of the current that feeds the output node (the
//! load takes its mean I_out); its peak-to-peak voltage ripple is ΔV = ΔQ/C with the
//! peak-to-peak charge ΔQ of that current over one period (ideal capacitor, ESR and ESL
//! neglected; Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 2,
//! capacitor voltage ripple). ΔQ is computed exactly from the piecewise-linear current of each
//! model; the textbook closed forms follow as special cases:
//!
//! ```text
//! buck (inductor triangle ΔI at f_sw):        ΔV = ΔI / (8·f_sw·C)
//! push-pull, full bridge (triangle at 2·f_sw): ΔV = ΔI / (16·f_sw·C)   (without leakage)
//! boost (rectifier current, CCM):             ΔV = I_out·D / (f_sw·C)   (when I_valley ≥ I_out)
//! flyback (rectifier current, CCM):           ΔV = I_out·D / (f_sw·C)   (n·I_min ≥ I_out, L_lk = 0)
//! ```
//!
//! The exact ΔQ also covers the cases the closed forms miss: the boost and flyback in DCM or
//! with a valley below I_out, and the three-segment inductor current of the full bridge with
//! leakage (module documentation of [`super::full_bridge`], steps 1 to 3).
//!
//! # Output inductance of push-pull and full bridge
//!
//! Both models take the ripple ΔI; [`super::PushPullOperatingPoint::with_output_inductance`]
//! and [`super::FullBridgeOperatingPoint::with_output_inductance`] take L_o instead. Push-pull:
//! `ΔI = (V_in/n − V_out)·D/(L_o·f_sw)` (the inverse of
//! [`super::PushPullOperatingPoint::output_inductance`]). Full bridge: without leakage
//! `ΔI = V_out·(1 − D_eff)·T_h/L_o`; with leakage the exact model's L_o(ΔI)
//! ([`super::FullBridgeWaveforms::l_out`]) falls strictly with ΔI, so bisection on ΔI in
//! (0, 2·I_out] inverts it.
//!
//! # Flyback magnetizing inductance
//!
//! From the ripple target ΔI = I_pk − I_min of the magnetizing current in CCM: the volt-second
//! balance of the model ([`super::flyback`], CCM) with V_r = n·V_out, S = L_m + L_lk,
//! k = L_m/S, gives `ΔI = V_in·D_eff·T/S` and `D_eff = V_r/(k·V_in + V_r)`, so
//!
//! ```text
//! S = (V_in·V_r·T/ΔI + V_in·L_lk) / (V_in + V_r),   L_m = S − L_lk
//! ```
//!
//! (without leakage L_m = V_in·D·T/ΔI with D = V_r/(V_in + V_r)). The CCM/DCM boundary
//! L_m,crit is where the valley reaches zero. Without leakage it is Erickson & Maksimović's
//! K = K_crit = (1 − D)² of the buck-boost (3rd ed., ch. 5) with L = L_m/n² referred to the
//! secondary and R = V_out/I_out: `L_m,crit = n²·(1 − D)²·V_out/(2·I_out·f_sw)`; with leakage
//! it is found by bisection on the mode of [`super::FlybackOperatingPoint::waveforms`].

use super::{
    BoostMode, BoostOperatingPoint, BuckOperatingPoint, FlybackMode, FlybackOperatingPoint,
    FullBridgeOperatingPoint, HalfBridgeOperatingPoint, PushPullOperatingPoint,
};
use crate::passives::ripple::{capacitance_for_ripple, charge_swing, ripple_for_capacitance};
use crate::passives::{CapacitorCurrent, InductanceInput, Resolved};
use crate::{Error, Result};

/// Iteration limit of the bisections in this module.
const MAX_BISECTIONS: usize = 200;

impl BuckOperatingPoint {
    /// Corner points (t in s, i in A) of the current into the output node: the inductor
    /// triangle I_out ∓ ΔI/2 over D·T and (1 − D)·T.
    fn output_current_points(&self) -> Result<Vec<(f64, f64)>> {
        self.validate()?;
        let t = 1.0 / self.f_sw;
        let (i_v, i_p) = (
            self.i_out - 0.5 * self.i_ripple,
            self.i_out + 0.5 * self.i_ripple,
        );
        Ok(vec![(0.0, i_v), (self.duty() * t, i_p), (t, i_v)])
    }

    /// Peak-to-peak charge in C of the output capacitor current.
    fn output_ripple_charge(&self) -> Result<f64> {
        charge_swing(&self.output_current_points()?)
    }

    /// Current of the output capacitor over one period of its ripple (ΔI/√12 RMS)
    /// ([`CapacitorCurrent`]: RMS value, ESR loss, voltage ripple with ESR; module
    /// documentation of `topology::filter`).
    /// Forced continuous conduction (synchronous rectifier); for a diode buck with
    /// ΔI/2 > I_out see [`Self::model_warnings`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self) -> Result<CapacitorCurrent> {
        CapacitorCurrent::new(&self.output_current_points()?)
    }

    /// Output capacitance in F for the peak-to-peak output voltage ripple `delta_v` in V
    /// (finite, > 0): `C = ΔI/(8·f_sw·ΔV)` (module documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ripple, or ΔI = 0 (no
    /// capacitor current).
    pub fn output_capacitance(&self, delta_v: f64) -> Result<f64> {
        capacitance_for_ripple(self.output_ripple_charge()?, delta_v)
    }

    /// Peak-to-peak output voltage ripple `ΔI/(8·f_sw·C)` in V with the output capacitance
    /// `c` in F (finite, > 0).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or capacitance.
    pub fn output_voltage_ripple(&self, c: f64) -> Result<f64> {
        ripple_for_capacitance(self.output_ripple_charge()?, c)
    }

    /// Operating point from the ripple `i_ripple` in A and/or an inductance given as a value
    /// or as model parameters ([`InductanceInput`]); the rules of
    /// [`Self::from_ripple_or_inductance`] apply to the resolved inductance. Also returns the
    /// resolved inductance and its source (`None` when `l` is empty). Voltages in V, `i_out`
    /// in A, `f_sw` in Hz.
    ///
    /// # Errors
    ///
    /// As [`InductanceInput::resolve`] and [`Self::from_ripple_or_inductance`].
    pub fn from_ripple_or_inductance_input(
        v_in: f64,
        v_out: f64,
        i_out: f64,
        f_sw: f64,
        i_ripple: Option<f64>,
        l: &InductanceInput,
    ) -> Result<(Self, Option<Resolved>)> {
        let resolved = (!l.is_empty()).then(|| l.resolve()).transpose()?;
        let op = Self::from_ripple_or_inductance(
            v_in,
            v_out,
            i_out,
            f_sw,
            i_ripple,
            resolved.map(|r| r.value),
        )?;
        Ok((op, resolved))
    }
}

impl BoostOperatingPoint {
    /// Corner points (t in s, i in A) of the current into the output node, the rectifier
    /// current: zero during the on-time D·T, then the inductor current falling from I_peak to
    /// I_valley (CCM) or to zero over D_2·T (DCM, diode rectifier).
    fn output_current_points(&self, synchronous: bool) -> Result<Vec<(f64, f64)>> {
        let w = self.waveform(synchronous)?;
        let t = 1.0 / self.f_sw;
        let t_on = w.duty * t;
        Ok(match w.mode {
            BoostMode::Ccm => vec![(0.0, 0.0), (t_on, 0.0), (t_on, w.i_peak), (t, w.i_valley)],
            BoostMode::Dcm => {
                let t_off = (t_on + w.duty_rectifier * t).min(t);
                vec![
                    (0.0, 0.0),
                    (t_on, 0.0),
                    (t_on, w.i_peak),
                    (t_off, 0.0),
                    (t, 0.0),
                ]
            }
        })
    }

    /// Peak-to-peak charge in C of the output capacitor current i_rectifier − I_out.
    fn output_ripple_charge(&self, synchronous: bool) -> Result<f64> {
        charge_swing(&self.output_current_points(synchronous)?)
    }

    /// Current of the output capacitor over one period of its ripple (`synchronous`: forced CCM of a
    /// synchronous rectifier, else a diode with DCM; √(I_rect,rms² − I_out²) RMS)
    /// ([`CapacitorCurrent`]: RMS value, ESR loss, voltage ripple with ESR; module
    /// documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self, synchronous: bool) -> Result<CapacitorCurrent> {
        CapacitorCurrent::new(&self.output_current_points(synchronous)?)
    }

    /// Output capacitance in F for the peak-to-peak output voltage ripple `delta_v` in V
    /// (finite, > 0), from the exact rectifier current (`synchronous`: forced CCM of a
    /// synchronous rectifier, else a diode with DCM); `C = I_out·D/(f_sw·ΔV)` when the valley
    /// stays at or above I_out (module documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ripple, or I_out = 0 (no
    /// capacitor current).
    pub fn output_capacitance(&self, synchronous: bool, delta_v: f64) -> Result<f64> {
        capacitance_for_ripple(self.output_ripple_charge(synchronous)?, delta_v)
    }

    /// Peak-to-peak output voltage ripple in V with the output capacitance `c` in F
    /// (finite, > 0), inverse of [`Self::output_capacitance`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or capacitance.
    pub fn output_voltage_ripple(&self, synchronous: bool, c: f64) -> Result<f64> {
        ripple_for_capacitance(self.output_ripple_charge(synchronous)?, c)
    }

    /// Operating point from the ripple and/or an inductance given as a value or as model
    /// parameters; same rules as
    /// [`BuckOperatingPoint::from_ripple_or_inductance_input`].
    ///
    /// # Errors
    ///
    /// As [`InductanceInput::resolve`] and [`Self::from_ripple_or_inductance`].
    pub fn from_ripple_or_inductance_input(
        v_in: f64,
        v_out: f64,
        i_out: f64,
        f_sw: f64,
        i_ripple: Option<f64>,
        l: &InductanceInput,
    ) -> Result<(Self, Option<Resolved>)> {
        let resolved = (!l.is_empty()).then(|| l.resolve()).transpose()?;
        let op = Self::from_ripple_or_inductance(
            v_in,
            v_out,
            i_out,
            f_sw,
            i_ripple,
            resolved.map(|r| r.value),
        )?;
        Ok((op, resolved))
    }
}

impl HalfBridgeOperatingPoint {
    /// Current of a capacitor at the output over one switching period: the AC part of the
    /// inductor triangle, ΔI/√12 RMS for both directions of the power flow
    /// ([`CapacitorCurrent`]; module documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self) -> Result<CapacitorCurrent> {
        self.validate()?;
        let t = 1.0 / self.f_sw;
        let (i_v, i_p) = self.commutation_currents();
        CapacitorCurrent::new(&[(0.0, i_v), (self.duty() * t, i_p), (t, i_v)])
    }
}

impl PushPullOperatingPoint {
    /// Corner points (t in s, i in A) of the current into the output node: the inductor
    /// triangle I_out ∓ ΔI/2, rising over D·T, period T/2.
    fn output_current_points(&self) -> Result<Vec<(f64, f64)>> {
        self.validate()?;
        let t = 1.0 / self.f_sw;
        let (i_v, i_p) = (
            self.i_out - 0.5 * self.i_ripple,
            self.i_out + 0.5 * self.i_ripple,
        );
        Ok(vec![(0.0, i_v), (self.duty() * t, i_p), (0.5 * t, i_v)])
    }

    /// Peak-to-peak charge in C of the output capacitor current.
    fn output_ripple_charge(&self) -> Result<f64> {
        charge_swing(&self.output_current_points()?)
    }

    /// Current of the output capacitor over one period of its ripple (half a switching period,
    /// ΔI/√12 RMS)
    /// ([`CapacitorCurrent`]: RMS value, ESR loss, voltage ripple with ESR; module
    /// documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self) -> Result<CapacitorCurrent> {
        CapacitorCurrent::new(&self.output_current_points()?)
    }

    /// Output capacitance in F for the peak-to-peak output voltage ripple `delta_v` in V
    /// (finite, > 0): `C = ΔI/(16·f_sw·ΔV)` (the filter sees 2·f_sw).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ripple, or ΔI = 0.
    pub fn output_capacitance(&self, delta_v: f64) -> Result<f64> {
        capacitance_for_ripple(self.output_ripple_charge()?, delta_v)
    }

    /// Peak-to-peak output voltage ripple `ΔI/(16·f_sw·C)` in V with the output capacitance
    /// `c` in F (finite, > 0).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or capacitance.
    pub fn output_voltage_ripple(&self, c: f64) -> Result<f64> {
        ripple_for_capacitance(self.output_ripple_charge()?, c)
    }

    /// This operating point with the ripple set by the output inductance `l_o` in H
    /// (finite, > 0): `ΔI = (V_in/n − V_out)·D/(L_o·f_sw)`, the inverse of
    /// [`Self::output_inductance`]
    /// (`i_ripple` of `self` is ignored).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid inductance or when the resulting operating
    /// point is invalid (e.g. DCM, I_out < ΔI/2).
    pub fn with_output_inductance(&self, l_o: f64) -> Result<Self> {
        crate::passives::check_positive("output inductance L_o (H)", l_o)?;
        let base = Self {
            i_ripple: 0.0,
            ..*self
        };
        base.validate()?;
        let di = (base.v_in / base.n - base.v_out) * base.duty() / (l_o * base.f_sw);
        let op = Self {
            i_ripple: crate::passives::finite("push-pull ripple (A)", di)?,
            ..base
        };
        op.validate()?;
        Ok(op)
    }
}

impl FullBridgeOperatingPoint {
    /// Corner points (t in s, i in A) of the current into the output node: the inductor
    /// current over one half period T_h, I_0 → I_v (t_c), I_v → I_p (t_p), I_p → I_0 (t_f).
    pub(super) fn output_current_points(&self) -> Result<Vec<(f64, f64)>> {
        let w = self.waveforms()?;
        let t_h = 0.5 / self.f_sw;
        let t_c = w.t_commutation;
        let t_p = t_c + w.duty_eff * t_h;
        Ok(vec![
            (0.0, w.i_commutation),
            (t_c, w.i_valley),
            (t_p.min(t_h), w.i_peak),
            (t_h, w.i_commutation),
        ])
    }

    /// Peak-to-peak charge in C of the output capacitor current.
    fn output_ripple_charge(&self) -> Result<f64> {
        charge_swing(&self.output_current_points()?)
    }

    /// Current of the output capacitor over one period of its ripple (half a switching period;
    /// ΔI/√12 RMS without leakage)
    /// ([`CapacitorCurrent`]: RMS value, ESR loss, voltage ripple with ESR; module
    /// documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self) -> Result<CapacitorCurrent> {
        CapacitorCurrent::new(&self.output_current_points()?)
    }

    /// Output capacitance in F for the peak-to-peak output voltage ripple `delta_v` in V
    /// (finite, > 0) from the exact inductor current; `C = ΔI/(16·f_sw·ΔV)` without leakage.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ripple, or ΔI = 0.
    pub fn output_capacitance(&self, delta_v: f64) -> Result<f64> {
        capacitance_for_ripple(self.output_ripple_charge()?, delta_v)
    }

    /// Peak-to-peak output voltage ripple in V with the output capacitance `c` in F
    /// (finite, > 0), inverse of [`Self::output_capacitance`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or capacitance.
    pub fn output_voltage_ripple(&self, c: f64) -> Result<f64> {
        ripple_for_capacitance(self.output_ripple_charge()?, c)
    }

    /// This operating point with the ripple ΔI that the output inductance `l_o` in H
    /// (finite, > 0) gives in the model (module documentation of `topology::filter`); `i_ripple` of
    /// `self` is ignored.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid inductance or operating point, for I_out = 0
    /// (only ΔI = 0, an infinite L_o, keeps CCM) or when L_o is so small that the inductor
    /// would enter DCM (valley current below 0 A, at ΔI = 2·I_out or, with
    /// leakage, below it) or the duty-cycle loss of the leakage leaves no operating point.
    pub fn with_output_inductance(&self, l_o: f64) -> Result<Self> {
        crate::passives::check_positive("output inductance L_o (H)", l_o)?;
        let base = Self {
            i_ripple: 0.0,
            ..*self
        };
        base.validate()?;
        if base.i_out <= 0.0 {
            return Err(Error::InvalidParameter(
                "full-bridge: a finite L_o needs i_out > 0 A (CCM)".into(),
            ));
        }
        let with = |di: f64| Self {
            i_ripple: di,
            ..base
        };
        let l_of = |di: f64| -> Result<f64> {
            with(di).waveforms()?.l_out.ok_or_else(|| {
                Error::InvalidParameter("full-bridge: no output inductance at ΔI = 0".into())
            })
        };
        if base.l_lk == 0.0 {
            let d_eff = base.n * base.v_out / base.v_in;
            let t_h = 0.5 / base.f_sw;
            let di = base.v_out * (1.0 - d_eff) * t_h / l_o;
            let op = with(crate::passives::finite("full-bridge ripple (A)", di)?);
            op.validate()?;
            return Ok(op);
        }
        // L_o(ΔI) falls strictly with ΔI where the model has a solution; above some ΔI (large
        // L_lk) the duty-cycle loss leaves none. The predicate "solvable and L_o(ΔI) > target"
        // is true below the root and false above it, so bisection on (0, 2·I_out] finds the
        // root, and the check at the end rejects a target outside the solvable range.
        let di_max = 2.0 * base.i_out;
        let below_root = |di: f64| matches!(l_of(di), Ok(l) if l > l_o);
        let (mut lo, mut hi) = (0.0, di_max);
        for _ in 0..MAX_BISECTIONS {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if below_root(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let di = 0.5 * (lo + hi);
        match l_of(di) {
            Ok(l) if (l - l_o).abs() <= 1e-9 * l_o => {}
            _ => {
                return Err(Error::InvalidParameter(format!(
                    "full-bridge: L_o = {l_o} H is too small: the model has no CCM operating \
                     point with it (ΔI would exceed 2·I_out = {di_max} A or the largest ripple \
                     that the leakage inductance allows)"
                )))
            }
        }
        let op = with(di);
        op.validate()?;
        Ok(op)
    }
}

impl FlybackOperatingPoint {
    /// Corner points (t in s, i in A) of the current into the output node, the rectifier
    /// current over one period from the switch turn-off: reset 0 → I_s (t_r), then falling to n·I_on at the
    /// switch turn-on and to 0 over the commutation t_c (CCM), or to 0 at D_2·T (DCM); zero
    /// while the switch conducts (module documentation of [`super::flyback`]).
    fn output_current_points(&self) -> Result<Vec<(f64, f64)>> {
        let w = self.waveforms()?;
        let t = 1.0 / self.f_sw;
        let t_r = w.t_reset;
        Ok(match w.mode {
            FlybackMode::Continuous => {
                let t_off = (1.0 - w.duty) * t;
                let t_end = (t_off + w.t_commutation).min(t);
                vec![
                    (0.0, 0.0),
                    (t_r, w.i_rectifier_peak),
                    (t_off.max(t_r), self.n * w.i_m_turn_on),
                    (t_end.max(t_r), 0.0),
                    (t, 0.0),
                ]
            }
            FlybackMode::Discontinuous => {
                let t_d = (w.d2 * t).clamp(t_r, t);
                vec![(0.0, 0.0), (t_r, w.i_rectifier_peak), (t_d, 0.0), (t, 0.0)]
            }
        })
    }

    /// Peak-to-peak charge in C of the output capacitor current i_rectifier − I_out.
    fn output_ripple_charge(&self) -> Result<f64> {
        charge_swing(&self.output_current_points()?)
    }

    /// Current of the output capacitor over one period of its ripple (√(I_rect,rms² − I_out²) RMS)
    /// ([`CapacitorCurrent`]: RMS value, ESR loss, voltage ripple with ESR; module
    /// documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point.
    pub fn output_capacitor_current(&self) -> Result<CapacitorCurrent> {
        CapacitorCurrent::new(&self.output_current_points()?)
    }

    /// Output capacitance in F for the peak-to-peak output voltage ripple `delta_v` in V
    /// (finite, > 0) from the exact rectifier current; `C = I_out·D/(f_sw·ΔV)` in CCM without
    /// leakage when n·I_min ≥ I_out (module documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or ripple, or I_out = 0.
    pub fn output_capacitance(&self, delta_v: f64) -> Result<f64> {
        capacitance_for_ripple(self.output_ripple_charge()?, delta_v)
    }

    /// Peak-to-peak output voltage ripple in V with the output capacitance `c` in F
    /// (finite, > 0), inverse of [`Self::output_capacitance`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for an invalid operating point or capacitance.
    pub fn output_voltage_ripple(&self, c: f64) -> Result<f64> {
        ripple_for_capacitance(self.output_ripple_charge()?, c)
    }

    /// Magnetizing inductance L_m in H (referred to the primary) that gives the
    /// peak-to-peak magnetizing current ripple `i_ripple` = I_pk − I_min in A (finite, > 0)
    /// in CCM, from `v_in`, `v_out`, `n`, `l_lk` and `f_sw` of this operating point (its
    /// `l_m` and `i_out` are not used; module documentation of `topology::filter`). Whether
    /// the point is in CCM with this L_m depends on I_out: compare with
    /// [`Self::critical_magnetizing_inductance`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid fields or ripple, or when the leakage alone
    /// already exceeds the inductance the ripple needs (L_m ≤ 0).
    pub fn magnetizing_inductance_for_ripple(&self, i_ripple: f64) -> Result<f64> {
        crate::passives::check_positive("magnetizing current ripple ΔI (A)", i_ripple)?;
        Self { l_m: 1.0, ..*self }.validate()?;
        let (v_in, v_r, l_lk) = (self.v_in, self.n * self.v_out, self.l_lk);
        let t = 1.0 / self.f_sw;
        let s = (v_in * v_r * t / i_ripple + v_in * l_lk) / (v_in + v_r);
        let l_m = crate::passives::finite("magnetizing inductance (H)", s - l_lk)?;
        if l_m <= 0.0 {
            return Err(Error::InvalidParameter(format!(
                "flyback: the ripple ΔI = {i_ripple} A needs L_m + L_lk = {s} H, not more than \
                 the leakage L_lk = {l_lk} H"
            )));
        }
        Ok(l_m)
    }

    /// Magnetizing inductance L_m,crit in H at the CCM/DCM boundary for the other fields of
    /// this operating point (its `l_m` is not used): CCM above, DCM below. Closed form
    /// `n²·(1 − D)²·V_out/(2·I_out·f_sw)` without leakage, bisection on the mode of
    /// [`Self::waveforms`] with leakage (module documentation of `topology::filter`).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParameter`] for invalid fields, I_out = 0 (no boundary: DCM for every
    /// L_m), or when the exact model has no solution next to its CCM range (large leakage,
    /// low clamp), so that no DCM operating point borders it.
    pub fn critical_magnetizing_inductance(&self) -> Result<f64> {
        let probe = Self { l_m: 1.0, ..*self };
        probe.validate()?;
        if self.i_out <= 0.0 {
            return Err(Error::InvalidParameter(
                "flyback: the CCM/DCM boundary needs i_out > 0 A".into(),
            ));
        }
        let (n, v_out, t) = (self.n, self.v_out, 1.0 / self.f_sw);
        let d = n * v_out / (self.v_in + n * v_out);
        let l_0 = n * n * (1.0 - d) * (1.0 - d) * v_out * t / (2.0 * self.i_out);
        let l_0 = crate::passives::finite("critical magnetizing inductance (H)", l_0)?;
        if self.l_lk == 0.0 {
            return Ok(l_0);
        }
        // Mode of the exact model at L_m: Some(true) CCM, Some(false) DCM, None no solution
        // (e.g. a negative discriminant of the CCM charge balance with a large leakage and a
        // low clamp). A boundary needs DCM just below and CCM just above.
        let mode = |l_m: f64| {
            Self { l_m, ..*self }
                .waveforms()
                .ok()
                .map(|w| w.mode == FlybackMode::Continuous)
        };
        let no_boundary = |why: &str| {
            Error::InvalidParameter(format!(
                "flyback: no CCM/DCM boundary inside the model's range ({why})"
            ))
        };
        let mut hi = l_0;
        let mut found = false;
        for _ in 0..MAX_BISECTIONS {
            if mode(hi) == Some(true) {
                found = true;
                break;
            }
            hi *= 2.0;
        }
        if !found {
            return Err(no_boundary("no CCM operating point for any L_m"));
        }
        let mut lo = hi;
        found = false;
        for _ in 0..MAX_BISECTIONS {
            lo *= 0.5;
            match mode(lo) {
                Some(true) => hi = lo,
                Some(false) => {
                    found = true;
                    break;
                }
                None => return Err(no_boundary("below the CCM range the model has no solution")),
            }
        }
        if !found {
            return Err(no_boundary("CCM down to the smallest L_m tried"));
        }
        for _ in 0..MAX_BISECTIONS {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            match mode(mid) {
                Some(true) => hi = mid,
                Some(false) => lo = mid,
                None => return Err(no_boundary("the model has no solution between DCM and CCM")),
            }
        }
        Ok(0.5 * (lo + hi))
    }
}
