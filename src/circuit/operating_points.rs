//! Losses of a switched circuit over many operating points, for load profiles
//! ([`crate::mission`]) of own circuits (jouleon/jouleon#421).
//!
//! A mission asks for the losses in every time step, thousands of times, at the operating point of the
//! profile and the present junction temperatures. [`OperatingPointLosses`] simulates the circuit once
//! per operating point and keeps the integrals of the waveforms: the device models (R_DS(on)(T_j),
//! V_CE0(T_j), switching energies) are evaluated at the present T_j in every step, and only the
//! influence of T_j on the *waveforms* waits for the next simulation. That influence is small, since the
//! on-state voltages are small against the voltages of the circuit; a circuit is simulated again when a
//! junction has moved by more than `refresh` from the temperatures of every simulation of this
//! operating point.

use std::collections::HashMap;

use super::losses::{prepare, CircuitLosses, DeviceSpec, Prepared};
use super::{Circuit, SwitchingResult};
use crate::{Error, Result};

/// Simulation of one operating point: the circuit, its waveforms and the averaging window (t_a, t_b) in s.
pub type OperatingPointRun = (Circuit, SwitchingResult, (f64, f64));

/// Losses of a circuit at any operating point, from as few simulations as possible (see the
/// [module docs](self)).
pub struct OperatingPointLosses<'a> {
    devices: &'a [DeviceSpec],
    refresh: f64,
    max_simulations: usize,
    simulate: SimulateAt<'a>,
    simulations: usize,
    /// Per operating point (bits of its values) the simulations: junction temperatures (°C) and data.
    done: HashMap<Vec<u64>, Vec<(Vec<f64>, Prepared)>>,
}

/// Simulates the circuit at an operating point (values in the order of the caller's profile) with its
/// devices at the junction temperatures in °C.
type SimulateAt<'a> = Box<dyn FnMut(&[f64], &[f64]) -> Result<OperatingPointRun> + 'a>;

impl<'a> OperatingPointLosses<'a> {
    /// `devices` are the device models. `simulate(op, t_j)` integrates the circuit at the operating
    /// point `op` with the on-state parameters at `t_j` in °C
    /// ([`super::electro_thermal::apply_junction_temperatures`]) and returns it with its waveforms and
    /// the averaging window, normally one period of the steady state. `refresh` in K (finite, > 0) is the
    /// largest distance of a junction temperature from that of a simulation that is used for it, e.g.
    /// 20 K. More than `max_simulations` (≥ 1) are refused.
    pub fn new(
        devices: &'a [DeviceSpec],
        refresh: f64,
        max_simulations: usize,
        simulate: impl FnMut(&[f64], &[f64]) -> Result<OperatingPointRun> + 'a,
    ) -> Result<Self> {
        if !(refresh.is_finite() && refresh > 0.0) || max_simulations == 0 {
            return Err(Error::InvalidParameter(format!(
                "refresh = {refresh} K must be finite and > 0, max_simulations = {max_simulations} >= 1"
            )));
        }
        Ok(Self {
            devices,
            refresh,
            max_simulations,
            simulate: Box::new(simulate),
            simulations: 0,
            done: HashMap::new(),
        })
    }

    /// Simulations so far (count).
    pub fn simulations(&self) -> usize {
        self.simulations
    }

    /// Losses in W at the operating point `op` with the device models at `t_j` in °C (one per device).
    ///
    /// Errors: those of the simulation and of [`super::losses::circuit_losses`];
    /// [`Error::InvalidParameter`] for a value that is not finite and when the simulations are used up:
    /// a profile that changes linearly has a new operating point in every step.
    pub fn losses(&mut self, op: &[f64], t_j: &[f64]) -> Result<CircuitLosses> {
        if op.iter().chain(t_j).any(|x| !x.is_finite()) || t_j.len() != self.devices.len() {
            return Err(Error::InvalidParameter(format!(
                "an operating point needs finite values and {} junction temperatures (°C)",
                self.devices.len()
            )));
        }
        // +0.0 and −0.0 are the same operating point.
        let key: Vec<u64> = op.iter().map(|x| (x + 0.0).to_bits()).collect();
        let distance = |t: &[f64]| {
            t.iter()
                .zip(t_j)
                .fold(0.0_f64, |d, (a, b)| d.max((a - b).abs()))
        };
        let runs = self.done.entry(key).or_default();
        let nearest = (0..runs.len()).min_by(|&a, &b| {
            let (a, b) = (distance(&runs[a].0), distance(&runs[b].0));
            a.total_cmp(&b)
        });
        if let Some(k) = nearest.filter(|&k| distance(&runs[k].0) <= self.refresh) {
            return runs[k].1.evaluate(t_j);
        }
        if self.simulations >= self.max_simulations {
            return Err(Error::InvalidParameter(format!(
                "more than {} simulations: the load profile has too many different operating points. \
                 Use a profile with steps, or fewer of them",
                self.max_simulations
            )));
        }
        self.simulations += 1;
        let (c, res, window) = (self.simulate)(op, t_j)?;
        let data = prepare(&c, &res, window, self.devices)?;
        let losses = data.evaluate(t_j)?;
        runs.push((t_j.to_vec(), data));
        Ok(losses)
    }
}
