//! Artificial network (AN, line impedance stabilisation network, LISN).

use serde::{Deserialize, Serialize};

use crate::circuit::{Circuit, NodeId};
use crate::{Error, Result};

/// One line of an artificial network (V-network) between the supply and the converter:
///
/// ```text
/// supply ──┬──┬───── L ─────┬── converter
///         C_s R_b          C_c
///          │  │             ├── measuring port
///          │  │            R_m
/// ref ─────┴──┴─────────────┴──────────────
/// ```
///
/// The disturbance voltage is the voltage over R_m, the input of the measuring receiver.
/// The voltage over C_c, which a laboratory adds from the calibration of its network, is not added:
/// with 0.1 µF the level is 0.2 dB too low at 150 kHz and less above.
///
/// The 50 µH type is the 50 Ω/50 µH V-network of CISPR 16-1-2 for 150 kHz to 30 MHz, reduced to
/// the parts that act there; the 5 µH type is the network of CISPR 25 for vehicles. Both give the
/// converter 50 Ω in parallel with L. The networks of the standards have further parts, for the
/// range below 150 kHz and against the influence of the supply; compare with the data of the
/// network in use when a value matters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ArtificialNetwork {
    /// Line inductance L in H (finite, > 0).
    pub l: f64,
    /// Capacitance C_s on the supply side in F (finite, > 0).
    pub c_supply: f64,
    /// Coupling capacitance C_c to the measuring port in F (finite, > 0).
    pub c_couple: f64,
    /// Resistance R_m at the measuring port in Ω (finite, > 0): the input of the receiver.
    pub r_measure: f64,
    /// Discharge resistance R_b in parallel with C_s in Ω (finite, > 0). It also ties the supply
    /// to the reference, which the simulation needs when nothing else does.
    pub r_bleed: f64,
}

/// Nodes of one line, see [`ArtificialNetwork::add_to`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetworkPort {
    /// Supply terminal.
    pub supply: NodeId,
    /// Converter terminal (equipment under test).
    pub equipment: NodeId,
    /// Reference (ground plane, protective earth).
    pub reference: NodeId,
}

impl ArtificialNetwork {
    /// 50 Ω/50 µH: L = 50 µH, C_s = 1 µF, C_c = 0.1 µF, R_m = 50 Ω, R_b = 1 MΩ.
    pub const LINE_50_UH: Self = Self {
        l: 50e-6,
        c_supply: 1e-6,
        c_couple: 0.1e-6,
        r_measure: 50.0,
        r_bleed: 1e6,
    };

    /// 5 µH/50 Ω: L = 5 µH, C_s = 1 µF, C_c = 0.1 µF, R_m = 50 Ω, R_b = 1 MΩ.
    pub const LINE_5_UH: Self = Self {
        l: 5e-6,
        ..Self::LINE_50_UH
    };

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        for (name, unit, x) in [
            ("l", "H", self.l),
            ("c_supply", "F", self.c_supply),
            ("c_couple", "F", self.c_couple),
            ("r_measure", "Ω", self.r_measure),
            ("r_bleed", "Ω", self.r_bleed),
        ] {
            if !(x.is_finite() && x > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "artificial network: {name} must be finite and > 0 {unit}, got {x}"
                )));
            }
        }
        Ok(())
    }

    /// Impedance in Ω between the converter terminal and the reference at the frequency `f` in Hz
    /// (finite, positive), as (real part, imaginary part), with the supply disconnected:
    /// Z = (jωL + R_b ∥ 1/(jωC_s)) ∥ (R_m + 1/(jωC_c)).
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn impedance(&self, f: f64) -> Result<(f64, f64)> {
        self.validate()?;
        if !(f.is_finite() && f > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "frequency must be finite and > 0 Hz, got {f}"
            )));
        }
        let w = 2.0 * std::f64::consts::PI * f;
        // R_b ∥ C_s = R_b·(1 − jx)/(1 + x²), x = ω·R_b·C_s.
        let x = w * self.r_bleed * self.c_supply;
        let (ar, ai) = (
            self.r_bleed / (1.0 + x * x),
            w * self.l - self.r_bleed * x / (1.0 + x * x),
        );
        let (br, bi) = (self.r_measure, -1.0 / (w * self.c_couple));
        let (nr, ni) = (ar * br - ai * bi, ar * bi + ai * br);
        let (dr, di) = (ar + br, ai + bi);
        let d = dr * dr + di * di;
        Ok(((nr * dr + ni * di) / d, (ni * dr - nr * di) / d))
    }

    /// Adds one line to the circuit `c`: the elements `{name}.L` (supply → converter), `{name}.CS`,
    /// `{name}.RB`, `{name}.CC`, `{name}.RM` and the node `{name}.m`, the measuring port, which is
    /// returned. All start values are 0.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid values.
    pub fn add_to(&self, c: &mut Circuit, name: &str, port: NetworkPort) -> Result<NodeId> {
        self.validate()?;
        let NetworkPort {
            supply,
            equipment,
            reference,
        } = port;
        let m = c.add_node(&format!("{name}.m"));
        c.inductor(&format!("{name}.L"), supply, equipment, self.l, 0.0);
        // A supply line at the reference shorts both.
        if supply != reference {
            c.capacitor(&format!("{name}.CS"), supply, reference, self.c_supply, 0.0)
                .resistor(&format!("{name}.RB"), supply, reference, self.r_bleed);
        }
        c.capacitor(&format!("{name}.CC"), equipment, m, self.c_couple, 0.0)
            .resistor(&format!("{name}.RM"), m, reference, self.r_measure);
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nominal impedance of the V-network: |50 Ω ∥ jωL| = 50/√(1 + (50/ωL)²) (CISPR 16-1-2).
    /// The coupling and supply capacitors move the real network away from it at the lower end.
    #[test]
    fn impedance_follows_the_nominal_curve() {
        for (an, l) in [
            (ArtificialNetwork::LINE_50_UH, 50e-6),
            (ArtificialNetwork::LINE_5_UH, 5e-6),
        ] {
            for f in [1e6, 3e6, 10e6, 30e6] {
                let (re, im) = an.impedance(f).unwrap();
                let wl = 2.0 * std::f64::consts::PI * f * l;
                let nominal = 50.0 / (1.0 + (50.0 / wl).powi(2)).sqrt();
                let z = re.hypot(im);
                assert!((z / nominal - 1.0).abs() < 0.02, "{f} Hz: {z} / {nominal}");
            }
        }
        // 150 kHz, 50 µH: nominal 34.3 Ω, tolerance of the standard ±20 %.
        let (re, im) = ArtificialNetwork::LINE_50_UH.impedance(150e3).unwrap();
        assert!((re.hypot(im) / 34.3 - 1.0).abs() < 0.2);
    }

    /// Hand calculation at ω = 1e6 rad/s with round values: branch A = j5 − j1 = j4 Ω (R_b → ∞),
    /// branch B = 50 − j10 Ω; Z = j4·(50 − j10)/(50 − j6) = (40 + j200)/(50 − j6)
    /// = ((40·50 − 200·6) + j(200·50 + 40·6))/2536 = 0.31546 + j4.03785 Ω.
    #[test]
    fn impedance_matches_a_hand_calculation() {
        let an = ArtificialNetwork {
            r_bleed: 1e12,
            ..ArtificialNetwork::LINE_5_UH
        };
        let (re, im) = an.impedance(1e6 / (2.0 * std::f64::consts::PI)).unwrap();
        assert!((re - 800.0 / 2536.0).abs() < 1e-6, "{re}");
        assert!((im - 10240.0 / 2536.0).abs() < 1e-6, "{im}");
    }

    #[test]
    fn bad_values_are_errors() {
        let an = ArtificialNetwork {
            l: 0.0,
            ..ArtificialNetwork::LINE_50_UH
        };
        assert!(an.validate().is_err());
        assert!(ArtificialNetwork::LINE_50_UH.impedance(0.0).is_err());
    }
}
