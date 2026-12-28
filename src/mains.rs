//! Harmonic currents of a device at the public mains against a table of limits (IEC 61000-3-2,
//! IEC 61000-3-12).
//!
//! The tables themselves are data with a source and live in `jouleon-library`; here is what they mean
//! for one device. A limit is given in one of three ways ([`HarmonicBasis`]): directly in A (class A and
//! B of IEC 61000-3-2), relative to the fundamental current (class C there, and IEC 61000-3-12, whose
//! reference current is close to it), or in A per W of active power (class D). The limits of
//! IEC 61000-3-12 depend on the short-circuit ratio R_sce of the point of connection,
//! R_sce = S_sc/S_equ, and are straight between the rows of the table.
//!
//! The result is a list of currents, limits and margins. It says nothing about whether a device meets a
//! standard: that takes the class, the operating conditions, the supply and the averaging of the
//! measurement (IEC 61000-4-7) that the standard asks for.

use serde::{Deserialize, Serialize};

use crate::power::{HarmonicContent, MAINS_ORDERS};
use crate::{Error, Result};

/// What the values of a [`HarmonicTable`] refer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarmonicBasis {
    /// RMS current in A.
    Current,
    /// Share of the RMS value of the fundamental current (1 = 100 %).
    Fundamental,
    /// RMS current in A per W of active power.
    Power,
}

/// Limit of one order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrderLimit {
    /// Order of the harmonic (2 … 40).
    pub order: u32,
    /// Limit in the unit of the [`HarmonicBasis`] (finite, > 0).
    pub value: f64,
    /// The limit is `value` times the power factor λ (order 3 of class C of IEC 61000-3-2).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub times_power_factor: bool,
    /// Upper bound of the limit in A (finite, > 0), e.g. class A as the bound of class D.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_most: Option<f64>,
}

/// Limits for one short-circuit ratio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicRow {
    /// Short-circuit ratio R_sce (dimensionless, finite, > 0); `None` if the table does not depend on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r_sce: Option<f64>,
    /// Limits per order, ascending.
    pub orders: Vec<OrderLimit>,
    /// Limit of the total harmonic current THC, in the unit of the [`HarmonicBasis`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thc: Option<f64>,
    /// Limit of the partial weighted harmonic current PWHC, in the unit of the [`HarmonicBasis`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pwhc: Option<f64>,
}

/// Table of limits of a standard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicTable {
    /// Unit of the values.
    pub basis: HarmonicBasis,
    /// One row, or rows with ascending R_sce and the same orders.
    pub rows: Vec<HarmonicRow>,
}

/// What the limits of a device depend on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MainsOperation {
    /// RMS value of the fundamental current of one phase in A (finite, > 0).
    pub i_1: f64,
    /// Active power in W (finite; used by [`HarmonicBasis::Power`], > 0 there).
    pub p: f64,
    /// Power factor λ (used where a limit depends on it; its magnitude counts).
    pub power_factor: Option<f64>,
    /// Short-circuit ratio R_sce (dimensionless). `None` takes the row with the lowest one, which has the
    /// lowest limits.
    pub r_sce: Option<f64>,
}

/// A current against its limit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HarmonicMargin {
    /// RMS current in A.
    pub current: f64,
    /// Limit in A; `None` where the table has none.
    pub limit: Option<f64>,
    /// Limit − current in A, negative above the limit.
    pub margin: Option<f64>,
    /// Current/limit (1 = at the limit).
    pub used: Option<f64>,
}

/// Currents of a device against a table of limits ([`HarmonicTable::compare`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicComparison {
    /// Orders 2 … 40, in this order.
    pub orders: Vec<HarmonicMargin>,
    /// Total harmonic current THC.
    pub thc: HarmonicMargin,
    /// Partial weighted harmonic current PWHC.
    pub pwhc: HarmonicMargin,
}

fn bad<T>(message: String) -> Result<T> {
    Err(Error::InvalidParameter(format!(
        "harmonic limits: {message}"
    )))
}

fn is_positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

impl HarmonicTable {
    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let Some(first) = self.rows.first() else {
            return bad("a table needs a row".into());
        };
        for row in &self.rows {
            if row.orders.is_empty() && row.thc.is_none() && row.pwhc.is_none() {
                return bad("a row needs a limit".into());
            }
            let orders = || row.orders.iter().map(|o| o.order);
            if orders().any(|n| !(2..=MAINS_ORDERS as u32).contains(&n))
                || row.orders.windows(2).any(|w| w[1].order <= w[0].order)
            {
                return bad(format!("the orders must ascend from 2 to {MAINS_ORDERS}"));
            }
            let limits = row.orders.iter().flat_map(|o| [Some(o.value), o.at_most]);
            let all = limits.chain([row.thc, row.pwhc, row.r_sce]).flatten();
            if let Some(v) = all.into_iter().find(|v| !is_positive(*v)) {
                return bad(format!("needs finite values > 0, got {v}"));
            }
            let same = orders().eq(first.orders.iter().map(|o| o.order))
                && row.thc.is_some() == first.thc.is_some()
                && row.pwhc.is_some() == first.pwhc.is_some();
            if self.rows.len() > 1 && (row.r_sce.is_none() || !same) {
                return bad("several rows need a short-circuit ratio and the same orders".into());
            }
        }
        if self.rows.windows(2).any(|w| w[1].r_sce <= w[0].r_sce) {
            return bad("the short-circuit ratios must ascend".into());
        }
        Ok(())
    }

    /// The RMS currents `currents` in A of one phase (orders 1, 2, …; what is missing is 0, orders above
    /// 40 do not count) against the limits for `operation`. A short-circuit ratio outside the rows takes
    /// the nearest row.
    ///
    /// Errors: [`Error::InvalidParameter`] for a table or operation outside the documented ranges, a
    /// current that is not finite and ≥ 0, a missing power factor where a limit depends on it.
    pub fn compare(
        &self,
        currents: &[f64],
        operation: &MainsOperation,
    ) -> Result<HarmonicComparison> {
        self.validate()?;
        if currents.iter().any(|i| !(i.is_finite() && *i >= 0.0)) {
            return bad("needs finite currents >= 0 A".into());
        }
        let unit = match self.basis {
            HarmonicBasis::Current => 1.0,
            HarmonicBasis::Fundamental => operation.i_1,
            HarmonicBasis::Power => operation.p,
        };
        if !is_positive(unit) {
            return bad(format!(
                "needs a fundamental current and an active power > 0, got {} A and {} W",
                operation.i_1, operation.p
            ));
        }
        if operation.r_sce.is_some_and(|r| !is_positive(r)) {
            return bad("the short-circuit ratio must be finite and > 0".into());
        }
        let factor = operation.power_factor.map(f64::abs);
        let depends = |o: &OrderLimit| o.times_power_factor;
        if self.rows.iter().flat_map(|r| &r.orders).any(depends)
            && !factor.is_some_and(|l| is_positive(l) && l <= 1.0 + 1e-9)
        {
            return bad("the limit needs a power factor in (0, 1]".into());
        }

        // The two rows around R_sce and the place between them.
        let ratio = |r: &HarmonicRow| r.r_sce.unwrap_or(0.0);
        let at = operation.r_sce.unwrap_or_else(|| ratio(&self.rows[0]));
        let above = self.rows.iter().position(|r| ratio(r) >= at);
        let k = above.unwrap_or(self.rows.len() - 1);
        let (hi, lo) = (&self.rows[k], &self.rows[k.saturating_sub(1)]);
        let x = match ratio(hi) - ratio(lo) {
            d if d > 0.0 => ((at - ratio(lo)) / d).clamp(0.0, 1.0),
            _ => 1.0,
        };
        let between = |a: f64, b: f64| a + x * (b - a);

        let limit_of = |order: usize| {
            let j = hi.orders.iter().position(|o| o.order as usize == order)?;
            let (a, b) = (&lo.orders[j], &hi.orders[j]);
            let value = |o: &OrderLimit| match o.times_power_factor {
                true => o.value * factor.unwrap_or(0.0),
                false => o.value,
            };
            let limit = unit * between(value(a), value(b));
            Some(b.at_most.map_or(limit, |m| limit.min(m)))
        };
        let together = |a: Option<f64>, b: Option<f64>| Some(unit * between(a?, b?));
        let margin = |current: f64, limit: Option<f64>| HarmonicMargin {
            current,
            limit,
            margin: limit.map(|l| l - current),
            used: limit.map(|l| current / l),
        };
        let current = |order: usize| currents.get(order - 1).copied().unwrap_or(0.0);
        let content = HarmonicContent::new(currents);
        Ok(HarmonicComparison {
            orders: (2..=MAINS_ORDERS)
                .map(|n| margin(current(n), limit_of(n)))
                .collect(),
            thc: margin(content.thc, together(lo.thc, hi.thc)),
            pwhc: margin(content.pwhc, together(lo.pwhc, hi.pwhc)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(order: u32, value: f64) -> OrderLimit {
        OrderLimit {
            order,
            value,
            times_power_factor: false,
            at_most: None,
        }
    }

    fn row(r_sce: Option<f64>, orders: Vec<OrderLimit>, thc: Option<f64>) -> HarmonicRow {
        HarmonicRow {
            r_sce,
            orders,
            thc,
            pwhc: thc,
        }
    }

    const OPERATION: MainsOperation = MainsOperation {
        i_1: 10.0,
        p: 200.0,
        power_factor: Some(0.9),
        r_sce: None,
    };

    fn near(a: Option<f64>, b: f64) {
        assert!(
            (a.unwrap() - b).abs() < 1e-12 * b.abs().max(1.0),
            "{a:?} {b}"
        );
    }

    #[test]
    fn limits_in_every_unit() {
        let currents = [10.0, 0.0, 2.0, 0.0, 1.0];
        let table = |basis, orders| HarmonicTable {
            basis,
            rows: vec![row(None, orders, None)],
        };
        // In A: order 3 has 2.3 A, order 4 no limit.
        let c = table(HarmonicBasis::Current, vec![order(3, 2.3), order(5, 1.14)]);
        let c = c.compare(&currents, &OPERATION).unwrap();
        assert_eq!(c.orders.len(), 39);
        near(c.orders[1].limit, 2.3);
        near(c.orders[1].margin, 0.3);
        near(c.orders[1].used, 2.0 / 2.3);
        assert_eq!((c.orders[2].limit, c.orders[2].margin), (None, None));
        near(Some(c.thc.current), 5f64.sqrt());
        assert_eq!(c.thc.limit, None);

        // Class C: 30 %·λ of the fundamental, 30 %·0.9·10 A = 2.7 A.
        let third = OrderLimit {
            times_power_factor: true,
            ..order(3, 0.3)
        };
        let t = table(HarmonicBasis::Fundamental, vec![third, order(5, 0.1)]);
        let c = t.compare(&currents, &OPERATION).unwrap();
        near(c.orders[1].limit, 2.7);
        near(c.orders[3].limit, 1.0);
        // A generating device has λ < 0.
        let back = MainsOperation {
            power_factor: Some(-0.9),
            ..OPERATION
        };
        near(t.compare(&currents, &back).unwrap().orders[1].limit, 2.7);
        let none = MainsOperation {
            power_factor: None,
            ..OPERATION
        };
        assert!(t.compare(&currents, &none).is_err());

        // Class D: 3.4 mA/W·200 W = 0.68 A, bounded by class A.
        let bounded = |at_most| OrderLimit {
            at_most: Some(at_most),
            ..order(3, 3.4e-3)
        };
        for (at_most, want) in [(2.3, 0.68), (0.5, 0.5)] {
            let t = table(HarmonicBasis::Power, vec![bounded(at_most)]);
            near(
                t.compare(&currents, &OPERATION).unwrap().orders[1].limit,
                want,
            );
        }
    }

    /// Rows for R_sce 33 and 66: the lowest without a ratio, straight in between, the nearest outside.
    #[test]
    fn short_circuit_ratio() {
        let rows = vec![
            row(Some(33.0), vec![order(5, 0.107)], Some(0.13)),
            row(Some(66.0), vec![order(5, 0.14)], Some(0.16)),
        ];
        let t = HarmonicTable {
            basis: HarmonicBasis::Fundamental,
            rows,
        };
        for (r_sce, i_5, thc) in [
            (None, 1.07, 1.3),
            (Some(10.0), 1.07, 1.3),
            (Some(33.0), 1.07, 1.3),
            (Some(49.5), 1.235, 1.45),
            (Some(66.0), 1.4, 1.6),
            (Some(500.0), 1.4, 1.6),
        ] {
            let o = MainsOperation { r_sce, ..OPERATION };
            let c = t.compare(&[10.0], &o).unwrap();
            near(c.orders[3].limit, i_5);
            near(c.thc.limit, thc);
            near(c.pwhc.limit, thc);
            near(c.orders[3].margin, i_5);
        }
    }

    #[test]
    fn bad_input_is_an_error() {
        let table = |rows| HarmonicTable {
            basis: HarmonicBasis::Fundamental,
            rows,
        };
        let one = |o| table(vec![row(None, vec![o], None)]);
        assert!(table(vec![]).validate().is_err());
        assert!(table(vec![row(None, vec![], None)]).validate().is_err());
        assert!(one(order(1, 1.0)).validate().is_err());
        assert!(one(order(41, 1.0)).validate().is_err());
        assert!(one(order(3, f64::NAN)).validate().is_err());
        let twice = vec![order(3, 1.0), order(3, 1.0)];
        assert!(table(vec![row(None, twice, None)]).validate().is_err());
        let two = |a, b| {
            let r = |r_sce| row(r_sce, vec![order(3, 1.0)], None);
            table(vec![r(a), r(b)]).validate()
        };
        assert!(two(Some(33.0), Some(66.0)).is_ok());
        assert!(two(None, Some(66.0)).is_err());
        assert!(two(Some(66.0), Some(33.0)).is_err());

        let good = one(order(3, 0.1));
        assert!(good.compare(&[-1.0], &OPERATION).is_err());
        let with = |i_1, r_sce| {
            let o = MainsOperation {
                i_1,
                r_sce,
                ..OPERATION
            };
            good.compare(&[1.0], &o)
        };
        assert!(with(0.0, None).is_err());
        assert!(with(1.0, Some(f64::NAN)).is_err());
        assert!(with(1.0, None).is_ok());
    }
}
