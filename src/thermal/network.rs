//! Steady-state thermal networks on the nodal solver.
//!
//! The thermal–electrical analogy maps temperature rise over ambient (K) to potential,
//! heat flow (W) to current and thermal resistance (K/W) to resistance. Ambient is the
//! reference node, so the nodal equations `G · ΔT = P` of [`crate::network::Network`] give the
//! node temperature rises directly (any heat-transfer text, e.g. Infineon AN2008-03, §2).
//!
//! [`SharedHeatsink`] builds the common case of several devices mounted on one heat sink:
//!
//! ```text
//!  P_k ─▶ junction k ──R_th,jc,k── case k ──R_th,cs,k──┐
//!                                                      ├── sink ──R_th,sa── ambient
//!  P_m ─▶ junction m ──R_th,jc,m── case m ──R_th,cs,m──┘
//! ```
//!
//! with the closed form `T_s = T_a + R_th,sa · Σ P`, `T_c,k = T_s + R_th,cs,k · P_k`,
//! `T_j,k = T_c,k + R_th,jc,k · P_k` (series/parallel reduction of the network).
//!
//! For transient (mission-profile) simulation a network can also carry heat capacities from a
//! node to the thermal reference ([`ThermalNetwork::add_capacitance`]); the steady-state solves
//! ignore them. [`SharedHeatsink::transient_network`] builds the shared heat sink with Cauer
//! ladders for the junction–case models and a lumped heat-sink capacity. The integrator is in
//! [`super::transient`].
//!
//! Besides ambient, a network can have places of a fixed temperature
//! ([`ThermalNetwork::add_resistance_to_temperature`]) and constant heat sources
//! ([`ThermalNetwork::add_heat_source`]).

use serde::{Deserialize, Serialize};

use super::Foster;
use crate::coupling::{solve_network_coupled, FixedPointOptions, NetworkCoupledResult};
use crate::network::{Network, Node};
use crate::{Error, Result};

/// A linear steady-state thermal network: thermal resistances between nodes and to ambient.
///
/// Nodes are numbered `0..node_count`; `None` is ambient (the reference node). Heat (W) is
/// injected per node when solving. Every node needs a resistive path to ambient, otherwise the
/// solve returns [`Error::SingularMatrix`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ThermalNetwork {
    nodes: usize,
    resistances: Vec<(Node, Node, f64)>,
    /// Heat capacities `(node, c)` in J/K, summed per node. Only used by transient solves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    capacitances: Vec<(usize, f64)>,
    /// Resistances `(node, r, t)` in K/W to places of the fixed temperature `t` in °C.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    fixed: Vec<(usize, f64, f64)>,
    /// Constant heat `(node, p)` in W into a node, summed per node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    heat: Vec<(usize, f64)>,
}

/// Dense matrices of a [`ThermalNetwork`] with n nodes ([`ThermalNetwork::assemble`]).
pub(crate) struct ThermalMatrices {
    /// Conductance matrix G (n × n, row-major) in W/K, with the resistances to ambient and to fixed
    /// temperatures on its diagonal.
    pub g: Vec<f64>,
    /// Conductance of every node to ambient in W/K.
    pub b: Vec<f64>,
    /// Constant heat into every node in W: the heat sources, and T/r of each resistance r to a fixed
    /// temperature T in °C.
    pub s: Vec<f64>,
    /// Heat capacity of every node in J/K.
    pub c: Vec<f64>,
}

impl ThermalNetwork {
    /// Creates a network with `nodes` non-ambient nodes and no resistances.
    pub fn new(nodes: usize) -> Self {
        Self {
            nodes,
            resistances: Vec::new(),
            capacitances: Vec::new(),
            fixed: Vec::new(),
            heat: Vec::new(),
        }
    }

    /// Adds a thermal resistance `r_th` in K/W (finite, `> 0`) from node `node` to a place that keeps
    /// the temperature `t` in °C (finite, above −273.15 °C) whatever heat flows: a cold plate, a coolant,
    /// a measured case temperature. It is a path like the one to ambient.
    pub fn add_resistance_to_temperature(
        &mut self,
        node: usize,
        r_th: f64,
        t: f64,
    ) -> Result<&mut Self> {
        if !(r_th.is_finite() && r_th > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "thermal resistance r_th = {r_th} K/W must be finite and > 0"
            )));
        }
        check_fixed_temperature(t)?;
        self.check_node(node)?;
        self.fixed.push((node, r_th, t));
        Ok(self)
    }

    /// Adds a constant heat source `p` in W (finite; negative removes heat) at node `node`, for parts
    /// whose losses are known and not calculated. Several sources on one node add up.
    pub fn add_heat_source(&mut self, node: usize, p: f64) -> Result<&mut Self> {
        if !p.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "heat source p = {p} W must be finite"
            )));
        }
        self.check_node(node)?;
        self.heat.push((node, p));
        Ok(self)
    }

    /// Temperatures of all nodes in °C without other heat than the constant sources of the network, at
    /// the ambient temperature `t_ambient` in °C: the state on which the heat of the devices adds
    /// ([`Self::transfer_resistances`]).
    ///
    /// Errors: as [`Self::temperatures`].
    pub fn idle_temperatures(&self, t_ambient: f64) -> Result<Vec<f64>> {
        if self.fixed.is_empty() && self.heat.is_empty() {
            check_t_ambient(t_ambient)?;
            return Ok(vec![t_ambient; self.nodes]);
        }
        self.temperatures(&vec![0.0; self.nodes], t_ambient)
    }

    /// Adds a heat capacity `c` in J/K (finite, `> 0`) from node `node` to the thermal
    /// reference (the analogue of a capacitor to ground). Several capacities on one node add
    /// up. Steady-state solves ignore capacities; transient solves
    /// ([`super::ThermalTransient::network`]) use them. A node without capacity is massless: its
    /// temperature follows the others instantly.
    pub fn add_capacitance(&mut self, node: usize, c: f64) -> Result<&mut Self> {
        if !(c.is_finite() && c > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "heat capacity c = {c} J/K must be finite and > 0"
            )));
        }
        self.check_node(node)?;
        self.capacitances.push((node, c));
        Ok(self)
    }

    /// Sum of the time constants of the network in s: Σ C_i·R_ii over the nodes with a heat capacity C_i in
    /// J/K, where R_ii in K/W is the rise of node i per watt at node i. It is an upper bound of the slowest
    /// time constant and equal to it with one heat capacity, so after five times this value every
    /// natural mode has decayed below 1 %. 0 without a heat capacity.
    ///
    /// Reference: the time constants are the eigenvalues of R·C with the diagonal matrix C, and their sum is
    /// its trace; sum of the open-circuit time constants, B. L. Cochrun and A. Grabel, "A method for the
    /// determination of the transfer function of electronic circuits", IEEE Trans. Circuit Theory 20 (1973)
    /// 16-20.
    ///
    /// Errors: as [`Self::transfer_resistances`].
    pub fn time_constant_sum(&self) -> Result<f64> {
        let nodes: Vec<usize> = (0..self.nodes)
            .filter(|&n| self.capacitance(n) > 0.0)
            .collect();
        if nodes.is_empty() {
            return Ok(0.0);
        }
        let r = self.transfer_resistances(&nodes)?;
        let sum = (nodes.iter().enumerate())
            .map(|(k, &n)| self.capacitance(n) * r[k][k])
            .sum::<f64>();
        match sum.is_finite() {
            true => Ok(sum),
            false => Err(Error::NonFinite("sum of the thermal time constants".into())),
        }
    }

    /// Total heat capacity of node `node` in J/K (0 for a massless node or an index out of
    /// range).
    pub fn capacitance(&self, node: usize) -> f64 {
        self.capacitances
            .iter()
            .filter(|(n, _)| *n == node)
            .map(|(_, c)| c)
            .sum()
    }

    /// Dense assembly for the transient solver. Validates resistances and capacities first.
    pub(crate) fn assemble(&self) -> Result<ThermalMatrices> {
        self.validate()?;
        let n = self.nodes;
        let mut g = vec![0.0; n * n];
        let mut b = vec![0.0; n];
        for &(a, bb, r) in &self.resistances {
            let y = 1.0 / r;
            match (a, bb) {
                (Some(i), Some(j)) => {
                    g[i * n + i] += y;
                    g[j * n + j] += y;
                    g[i * n + j] -= y;
                    g[j * n + i] -= y;
                }
                (Some(i), None) | (None, Some(i)) => {
                    g[i * n + i] += y;
                    b[i] += y;
                }
                (None, None) => {}
            }
        }
        let mut s = vec![0.0; n];
        for &(i, r, t) in &self.fixed {
            g[i * n + i] += 1.0 / r;
            s[i] += t / r;
        }
        for &(i, p) in &self.heat {
            s[i] += p;
        }
        let mut c = vec![0.0; n];
        for &(i, ci) in &self.capacitances {
            if !(ci.is_finite() && ci > 0.0) {
                return Err(Error::InvalidParameter(format!("heat capacity {ci} J/K")));
            }
            self.check_node(i)?;
            c[i] += ci;
        }
        Ok(ThermalMatrices { g, b, s, c })
    }

    /// Number of non-ambient nodes.
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// Adds a thermal resistance `r_th` in K/W (finite, `> 0`) between nodes `a` and `b`
    /// (`None` = ambient). Node indices must be below [`ThermalNetwork::node_count`].
    pub fn add_resistance(&mut self, a: Node, b: Node, r_th: f64) -> Result<&mut Self> {
        if !(r_th.is_finite() && r_th > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "thermal resistance r_th = {r_th} K/W must be finite and > 0"
            )));
        }
        for n in [a, b].into_iter().flatten() {
            self.check_node(n)?;
        }
        if a == b {
            return Err(Error::InvalidParameter(format!(
                "thermal resistance connects node {a:?} to itself"
            )));
        }
        self.resistances.push((a, b, r_th));
        Ok(self)
    }

    fn check_node(&self, n: usize) -> Result<()> {
        if n >= self.nodes {
            return Err(Error::InvalidParameter(format!(
                "thermal node {n} out of range (network has {} nodes)",
                self.nodes
            )));
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        for &(a, b, r) in &self.resistances {
            if !(r.is_finite() && r > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "thermal resistance {r} K/W"
                )));
            }
            for n in [a, b].into_iter().flatten() {
                self.check_node(n)?;
            }
        }
        for &(n, r, t) in &self.fixed {
            if !(r.is_finite() && r > 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "thermal resistance {r} K/W"
                )));
            }
            check_fixed_temperature(t)?;
            self.check_node(n)?;
        }
        for &(n, p) in &self.heat {
            if !p.is_finite() {
                return Err(Error::InvalidParameter(format!("heat {p} W is not finite")));
            }
            self.check_node(n)?;
        }
        Ok(())
    }

    /// Steady-state temperature rise in K at every node caused by the heat `heat[i]` in W injected at
    /// node `i` (`heat.len()` must equal the node count): the rise over ambient in a network with
    /// resistances and capacities only, over [`Self::idle_temperatures`] in one with fixed temperatures
    /// or constant heat sources (superposition).
    ///
    /// Solves `G · ΔT = P` with [`crate::network::Network`].
    pub fn temperature_rise(&self, heat: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if heat.len() != self.nodes {
            return Err(Error::InvalidParameter(format!(
                "heat vector has {} entries, network has {} nodes",
                heat.len(),
                self.nodes
            )));
        }
        if let Some(p) = heat.iter().find(|p| !p.is_finite()) {
            return Err(Error::InvalidParameter(format!("heat {p} W is not finite")));
        }
        let mut net = Network::new(self.nodes);
        for &(a, b, r) in &self.resistances {
            net.add_resistance(a, b, r);
        }
        for &(n, r, _) in &self.fixed {
            net.add_resistance(Some(n), None, r);
        }
        for (i, &p) in heat.iter().enumerate() {
            if p != 0.0 {
                net.add_current_source(Some(i), p);
            }
        }
        let dt = net.solve()?;
        if dt.iter().all(|x| x.is_finite()) {
            Ok(dt)
        } else {
            Err(Error::SingularMatrix)
        }
    }

    /// Steady-state node temperatures in °C for the heat `heat[i]` in W at node `i` on top of the
    /// constant sources of the network, at the ambient temperature `t_ambient` in °C.
    pub fn temperatures(&self, heat: &[f64], t_ambient: f64) -> Result<Vec<f64>> {
        check_t_ambient(t_ambient)?;
        self.validate()?;
        // A resistance r to a place at T is one to ambient with the heat (T − T_a)/r into the node.
        let mut heat = heat.to_vec();
        let heat_at = |n: usize, p: f64, heat: &mut Vec<f64>| {
            if let Some(h) = heat.get_mut(n) {
                *h += p;
            }
        };
        for &(n, r, t) in &self.fixed {
            heat_at(n, (t - t_ambient) / r, &mut heat);
        }
        for &(n, p) in &self.heat {
            heat_at(n, p, &mut heat);
        }
        Ok(self
            .temperature_rise(&heat)?
            .into_iter()
            .map(|dt| t_ambient + dt)
            .collect())
    }

    /// Transfer resistances in K/W: entry `[i][j]` is the temperature rise at node `i` per watt
    /// injected at node `sources[j]` (column `j` of `G⁻¹`). By superposition,
    /// `ΔT_i = Σ_j Z[i][j] · P_j` for heat only at the `sources`.
    pub fn transfer_resistances(&self, sources: &[usize]) -> Result<Vec<Vec<f64>>> {
        let mut z = vec![vec![0.0; sources.len()]; self.nodes];
        for (j, &src) in sources.iter().enumerate() {
            self.check_node(src)?;
            let mut heat = vec![0.0; self.nodes];
            heat[src] = 1.0;
            for (row, dt) in z.iter_mut().zip(self.temperature_rise(&heat)?) {
                row[j] = dt;
            }
        }
        Ok(z)
    }
}

fn check_fixed_temperature(t: f64) -> Result<()> {
    if t.is_finite() && t > -273.15 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "fixed temperature {t} °C must be finite and above -273.15 °C"
        )))
    }
}

pub(crate) fn check_t_ambient(t_ambient: f64) -> Result<()> {
    if t_ambient.is_finite() && t_ambient > -273.15 {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "ambient temperature {t_ambient} °C must be finite and above -273.15 °C"
        )))
    }
}

/// One device on a [`SharedHeatsink`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatsinkDevice {
    /// Junction-to-case model; steady state uses R_th,jc = Σ R_i in K/W (must be `> 0`).
    pub junction_case: Foster,
    /// Case-to-sink resistance (thermal interface material) in K/W, finite and `> 0`.
    pub r_case_sink: f64,
}

/// Several devices on one heat sink (see the module docs for the network).
///
/// Node numbering of [`SharedHeatsink::network`] for `n` devices: junction `k` is node `k`,
/// case `k` is node `n + k`, the heat sink is node `2n`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharedHeatsink {
    /// Devices mounted on the heat sink (at least one).
    pub devices: Vec<HeatsinkDevice>,
    /// Heat sink to ambient resistance in K/W, finite and `> 0`.
    pub r_sink_ambient: f64,
}

/// Steady-state temperatures of a [`SharedHeatsink`], all in °C.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharedHeatsinkTemperatures {
    /// Junction temperature per device in °C.
    pub t_j: Vec<f64>,
    /// Case temperature per device in °C.
    pub t_case: Vec<f64>,
    /// Heat sink temperature in °C.
    pub t_sink: f64,
}

impl SharedHeatsink {
    /// Checks: at least one device, every resistance finite and `> 0` (K/W).
    pub fn validate(&self) -> Result<()> {
        if self.devices.is_empty() {
            return Err(Error::InvalidParameter(
                "shared heat sink needs at least one device".into(),
            ));
        }
        let pos = |x: f64| x.is_finite() && x > 0.0;
        if !pos(self.r_sink_ambient) {
            return Err(Error::InvalidParameter(format!(
                "r_sink_ambient = {} K/W must be finite and > 0",
                self.r_sink_ambient
            )));
        }
        for (k, d) in self.devices.iter().enumerate() {
            d.junction_case.validate()?;
            if !pos(d.junction_case.r_th()) || !pos(d.r_case_sink) {
                return Err(Error::InvalidParameter(format!(
                    "device {k}: R_th,jc = {} K/W and r_case_sink = {} K/W must be finite and > 0",
                    d.junction_case.r_th(),
                    d.r_case_sink
                )));
            }
        }
        Ok(())
    }

    /// Node index of the junction of device `k`.
    pub fn junction_node(&self, k: usize) -> usize {
        k
    }

    /// Node index of the case of device `k`.
    pub fn case_node(&self, k: usize) -> usize {
        self.devices.len() + k
    }

    /// Node index of the heat sink.
    pub fn sink_node(&self) -> usize {
        2 * self.devices.len()
    }

    /// Builds the thermal network (`2n + 1` nodes, numbering in the type docs).
    pub fn network(&self) -> Result<ThermalNetwork> {
        self.validate()?;
        let n = self.devices.len();
        let mut net = ThermalNetwork::new(2 * n + 1);
        let sink = Some(self.sink_node());
        net.add_resistance(sink, None, self.r_sink_ambient)?;
        for (k, d) in self.devices.iter().enumerate() {
            let (j, c) = (Some(self.junction_node(k)), Some(self.case_node(k)));
            net.add_resistance(j, c, d.junction_case.r_th())?;
            net.add_resistance(c, sink, d.r_case_sink)?;
        }
        Ok(net)
    }

    /// Builds a transient thermal network of the heat sink with heat capacities.
    ///
    /// Each junction–case Foster model is converted to its Cauer ladder
    /// ([`Foster::to_cauer`]; only the Cauer form may be continued by further elements,
    /// Infineon AN2008-03), whose last resistance ends at the case node. The case nodes are
    /// massless (the interface material has no capacity) and the heat sink is one lumped
    /// capacity `c_sink` in J/K (finite, `≥ 0`; 0 gives a massless sink).
    ///
    /// Node numbering: junction `k` is node `k` (it carries the first Cauer capacity), case `k`
    /// is node `n + k`, the heat sink is node `2n`, and the inner Cauer nodes follow from
    /// `2n + 1` on, device by device. The steady state equals [`Self::network`].
    pub fn transient_network(&self, c_sink: f64) -> Result<ThermalNetwork> {
        self.validate()?;
        if !(c_sink.is_finite() && c_sink >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "heat sink capacity c_sink = {c_sink} J/K must be finite and >= 0"
            )));
        }
        let n = self.devices.len();
        let ladders = self
            .devices
            .iter()
            .map(|d| d.junction_case.to_cauer())
            .collect::<Result<Vec<_>>>()?;
        let inner: usize = ladders
            .iter()
            .map(|l| l.elements.len().saturating_sub(1))
            .sum();
        let mut net = ThermalNetwork::new(2 * n + 1 + inner);
        let sink = self.sink_node();
        net.add_resistance(Some(sink), None, self.r_sink_ambient)?;
        if c_sink > 0.0 {
            net.add_capacitance(sink, c_sink)?;
        }
        let mut next = 2 * n + 1;
        for (k, (d, ladder)) in self.devices.iter().zip(&ladders).enumerate() {
            let case = self.case_node(k);
            let mut node = self.junction_node(k);
            for (s, stage) in ladder.elements.iter().enumerate() {
                net.add_capacitance(node, stage.c)?;
                let to = if s + 1 == ladder.elements.len() {
                    case
                } else {
                    next += 1;
                    next - 1
                };
                net.add_resistance(Some(node), Some(to), stage.r)?;
                node = to;
            }
            net.add_resistance(Some(case), Some(sink), d.r_case_sink)?;
        }
        Ok(net)
    }

    fn split(&self, node_t: &[f64]) -> SharedHeatsinkTemperatures {
        let n = self.devices.len();
        SharedHeatsinkTemperatures {
            t_j: node_t[..n].to_vec(),
            t_case: node_t[n..2 * n].to_vec(),
            t_sink: node_t[2 * n],
        }
    }

    /// Steady-state temperatures in °C for the device losses `losses[k]` in W (one per device)
    /// at ambient temperature `t_ambient` in °C.
    pub fn temperatures(
        &self,
        losses: &[f64],
        t_ambient: f64,
    ) -> Result<SharedHeatsinkTemperatures> {
        let net = self.network()?;
        if losses.len() != self.devices.len() {
            return Err(Error::InvalidParameter(format!(
                "{} losses given for {} devices",
                losses.len(),
                self.devices.len()
            )));
        }
        let mut heat = vec![0.0; net.node_count()];
        heat[..losses.len()].copy_from_slice(losses);
        Ok(self.split(&net.temperatures(&heat, t_ambient)?))
    }

    /// Electro-thermal steady state: finds junction temperatures with
    /// `T_j = T_a + Z · P(T_j)` by [`solve_network_coupled`].
    ///
    /// `loss_at` gets the junction temperatures in °C (one per device) and returns the losses
    /// in W (one per device). Returns the temperatures and the losses at the solution;
    /// thermal runaway gives [`Error::ThermalRunaway`].
    pub fn solve_coupled(
        &self,
        loss_at: impl FnMut(&[f64]) -> Result<Vec<f64>>,
        t_ambient: f64,
        options: &FixedPointOptions,
    ) -> Result<(SharedHeatsinkTemperatures, NetworkCoupledResult)> {
        let net = self.network()?;
        let device_nodes: Vec<usize> = (0..self.devices.len()).collect();
        let res = solve_network_coupled(&net, &device_nodes, loss_at, t_ambient, options)?;
        Ok((self.split(&res.node_temperatures), res))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermal::FosterElement;

    fn device(r_jc: f64, r_cs: f64) -> HeatsinkDevice {
        HeatsinkDevice {
            junction_case: Foster::new(vec![
                FosterElement {
                    r: 0.25 * r_jc,
                    tau: 1e-3,
                },
                FosterElement {
                    r: 0.75 * r_jc,
                    tau: 1e-1,
                },
            ])
            .unwrap(),
            r_case_sink: r_cs,
        }
    }

    #[test]
    fn two_devices_closed_form() {
        // Hand calculation: ΣP = 30 W, T_s = 40 + 0.5·30 = 55 °C,
        // T_c = [55 + 0.2·10, 55 + 0.1·20] = [57, 57] °C,
        // T_j = [57 + 0.5·10, 57 + 0.4·20] = [62, 65] °C.
        let hs = SharedHeatsink {
            devices: vec![device(0.5, 0.2), device(0.4, 0.1)],
            r_sink_ambient: 0.5,
        };
        let t = hs.temperatures(&[10.0, 20.0], 40.0).unwrap();
        for (got, want) in t.t_j.iter().zip([62.0, 65.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        for (got, want) in t.t_case.iter().zip([57.0, 57.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
        assert!((t.t_sink - 55.0).abs() < 1e-12);
    }

    #[test]
    fn transfer_resistances_shared_sink() {
        // Z_jj = R_jc + R_cs + R_sa, Z_jk = R_sa (k ≠ j) for junction nodes.
        let hs = SharedHeatsink {
            devices: vec![device(0.5, 0.2), device(0.4, 0.1)],
            r_sink_ambient: 0.5,
        };
        let z = hs.network().unwrap().transfer_resistances(&[0, 1]).unwrap();
        let want = [[1.2, 0.5], [0.5, 1.0]];
        for i in 0..2 {
            for j in 0..2 {
                assert!((z[i][j] - want[i][j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn invalid_inputs() {
        let mut net = ThermalNetwork::new(2);
        assert!(net.add_resistance(Some(0), None, 0.0).is_err());
        assert!(net.add_resistance(Some(0), None, f64::NAN).is_err());
        assert!(net.add_resistance(Some(2), None, 1.0).is_err());
        assert!(net.add_resistance(Some(1), Some(1), 1.0).is_err());
        net.add_resistance(Some(0), None, 1.0).unwrap();
        // node 1 floats
        assert_eq!(
            net.temperature_rise(&[1.0, 0.0]),
            Err(Error::SingularMatrix)
        );
        assert!(net.temperature_rise(&[1.0]).is_err());
        net.add_resistance(Some(1), Some(0), 1.0).unwrap();
        assert!(net.temperature_rise(&[f64::NAN, 0.0]).is_err());
        assert!(net.temperatures(&[1.0, 0.0], f64::NAN).is_err());
        let hs = SharedHeatsink {
            devices: vec![],
            r_sink_ambient: 1.0,
        };
        assert!(hs.network().is_err());
        let hs = SharedHeatsink {
            devices: vec![device(0.5, 0.0)],
            r_sink_ambient: 1.0,
        };
        assert!(hs.network().is_err());
        let hs = SharedHeatsink {
            devices: vec![device(0.5, 0.1)],
            r_sink_ambient: 1.0,
        };
        assert!(hs.temperatures(&[1.0, 2.0], 25.0).is_err());
    }
}
