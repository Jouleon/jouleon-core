//! Electro-thermal run of an arbitrary switched circuit with datasheet device models (own
//! circuits drawn in the schematic editor, V22-CORE-01).
//!
//! The converter templates ([`super::templates`]) build their circuit from a device model at
//! the junction temperature and re-simulate it at every T_j iterate. This module does the
//! same for any [`Circuit`] whose semiconductor elements are described by [`DeviceSpec`]s:
//!
//! 1. [`apply_junction_temperatures`] sets the on-state parameters of every device element to
//!    the device model at its junction temperature: a MOSFET switch element gets
//!    r_on = R_DS(on)(T_j) = R_25·(1 + TC·(T_j − 25 °C)) ([`MosfetParams::r_ds_on_checked`]),
//!    an IGBT element r_on = r_CE(T_j) and v_ce0 = V_CE0(T_j) ([`crate::losses::IgbtParams`]),
//!    a diode element r_on = r_F(T_j) and v_f0 = V_F0(T_j) ([`crate::losses::DiodeParams`]).
//!    Off-state resistances and gate signals stay as given. The conduction loss of the device
//!    model and the power the element dissipates in the simulation are then the same integral
//!    (Graovac/Pürschel, section 2: P = V₀·I_avg + r·I_rms²).
//! 2. The caller's `simulate` closure integrates the circuit (transient or periodic steady
//!    state) and names the averaging window.
//! 3. [`super::losses::circuit_losses`] evaluates conduction, switching and reverse-recovery
//!    losses per device on the simulated waveforms.
//! 4. With [`CircuitJunction::Coupled`] the junction temperatures are the fixed point
//!    T_j = T_a + Z·P(T_j) of [`solve_network_coupled`] on the given thermal network (any
//!    topology: own paths, shared heat sinks, common case nodes), re-simulating the circuit at
//!    every iterate, exactly like [`super::templates::simulate_periodic`] does for its templates.
//!
//! [`MosfetParams::r_ds_on_checked`]: crate::losses::MosfetParams::r_ds_on_checked

use serde::{Deserialize, Serialize};

use super::losses::{
    circuit_losses_with_elements, CircuitLosses, DeviceSpec, ElementLosses, SwitchModel,
};
use super::{Circuit, ElementKind, SwitchingResult};
use crate::coupling::{solve_network_coupled, FixedPointOptions};
use crate::thermal::ThermalNetwork;
use crate::{Error, Result};

/// Thermal model of an electro-thermal circuit run: device k heats node `device_nodes[k]` of
/// `network`, whose ambient is `t_ambient`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitThermal {
    /// Steady-state thermal network (resistances in K/W to other nodes and to ambient).
    pub network: ThermalNetwork,
    /// Junction node of every device in [`ThermalNetwork`] node numbering, one per
    /// [`DeviceSpec`] in the same order.
    pub device_nodes: Vec<usize>,
    /// Ambient temperature in °C.
    pub t_ambient: f64,
    /// Options of the T_j fixed-point iteration.
    pub options: FixedPointOptions,
}

/// Junction temperatures of [`simulate_electro_thermal`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CircuitJunction {
    /// Every device at this junction temperature in °C (no thermal coupling).
    Fixed(f64),
    /// Electro-thermal steady state on a thermal network.
    Coupled(CircuitThermal),
}

/// Result of [`simulate_electro_thermal`].
#[derive(Debug, Clone)]
pub struct CircuitElectroThermal<T> {
    /// The circuit with the on-state parameters at the final junction temperatures.
    pub circuit: Circuit,
    /// Waveforms of that circuit (from the last simulation).
    pub waveforms: SwitchingResult,
    /// Averaging window (t_a, t_b) in s of the losses.
    pub window: (f64, f64),
    /// Extra output of the caller's simulation (e.g. a steady-state residual).
    pub extra: T,
    /// Device losses (W) at the final junction temperatures, in device order.
    pub losses: CircuitLosses,
    /// Per-element split of `losses` (switch before diode per device).
    pub element_losses: Vec<ElementLosses>,
    /// Junction temperature per device in °C.
    pub t_j: Vec<f64>,
    /// Temperature of every node of the thermal network in °C (empty for
    /// [`CircuitJunction::Fixed`]).
    pub node_temperatures: Vec<f64>,
    /// Fixed-point iterations (0 for [`CircuitJunction::Fixed`]).
    pub iterations: usize,
}

fn element_index(c: &Circuit, name: &str) -> Result<usize> {
    c.elements
        .iter()
        .position(|e| e.name == name)
        .ok_or_else(|| Error::InvalidParameter(format!("device element {name} not found")))
}

/// Sets the on-state parameters of every device element of `c` to its device model at the
/// junction temperature `t_j[k]` (°C) of device k (see the [module docs](self)): MOSFET switch
/// r_on = R_DS(on)(T_j); IGBT r_on = r_CE(T_j), v_ce0 = V_CE0(T_j); diode r_on = r_F(T_j),
/// v_f0 = V_F0(T_j); thyristor with a diode model r_on = r_F(T_j), v_t0 = V_F0(T_j).
///
/// Errors: [`Error::InvalidParameter`] for a `t_j` of the wrong length, an unknown element
/// name, an element of the wrong kind (a MOSFET model needs a [`ElementKind::Switch`], an IGBT
/// model an [`ElementKind::Igbt`], a diode model an [`ElementKind::Diode`] or
/// [`ElementKind::Thyristor`]) and the range
/// errors of the device models (e.g. a negative extrapolated resistance).
pub fn apply_junction_temperatures(
    c: &mut Circuit,
    devices: &[DeviceSpec],
    t_j: &[f64],
) -> Result<()> {
    if t_j.len() != devices.len() {
        return Err(Error::InvalidParameter(format!(
            "t_j needs {} junction temperatures (°C), got {}",
            devices.len(),
            t_j.len()
        )));
    }
    for (d, &t) in devices.iter().zip(t_j) {
        if let Some((name, model)) = &d.switch {
            let j = element_index(c, name)?;
            match (&mut c.elements[j].kind, model) {
                (ElementKind::Switch { r_on, .. }, SwitchModel::Mosfet(m)) => {
                    *r_on = m.r_ds_on_checked(t)?;
                }
                (ElementKind::Igbt { r_on, v_ce0, .. }, SwitchModel::Igbt(m)) => {
                    *r_on = m.r_ce(t)?;
                    *v_ce0 = m.v_ce0(t)?;
                }
                _ => {
                    return Err(Error::InvalidParameter(format!(
                        "{name}: a MOSFET model needs a switch element and an IGBT model an \
                         IGBT element"
                    )))
                }
            }
        }
        if let Some((name, m)) = &d.diode {
            let j = element_index(c, name)?;
            match &mut c.elements[j].kind {
                ElementKind::Diode { r_on, v_f0, .. } => {
                    *r_on = m.r_f(t)?;
                    *v_f0 = m.v_f0(t)?;
                }
                ElementKind::Thyristor { r_on, v_t0, .. } => {
                    *r_on = m.r_f(t)?;
                    *v_t0 = m.v_f0(t)?;
                }
                _ => {
                    return Err(Error::InvalidParameter(format!(
                        "{name}: a diode model needs a diode or thyristor element"
                    )))
                }
            }
        }
    }
    c.validate()
}

/// What the caller's simulation returns: waveforms, averaging window (t_a, t_b) in s and an
/// extra value passed through to [`CircuitElectroThermal::extra`].
pub type SimulationOutput<T> = (SwitchingResult, (f64, f64), T);

/// One build-simulate-evaluate pass at fixed junction temperatures.
type Pass<T> = (
    Circuit,
    SwitchingResult,
    (f64, f64),
    T,
    CircuitLosses,
    Vec<ElementLosses>,
);

/// Electro-thermal run of the circuit `c` with the device models `devices` (see the
/// [module docs](self)). `simulate` integrates a circuit (the given one with the device
/// parameters applied) and returns its waveforms, the averaging window (t_a, t_b) in s and an
/// extra value that is passed through to the result. It is called once for
/// [`CircuitJunction::Fixed`] and once per fixed-point iteration (plus at most once more) for
/// [`CircuitJunction::Coupled`].
///
/// With no devices the circuit is simulated once and the result has no losses.
///
/// Errors: those of [`apply_junction_temperatures`], of `simulate`, of
/// [`super::losses::circuit_losses`] and of [`solve_network_coupled`] (thermal runaway, no
/// convergence); [`Error::InvalidParameter`] for `device_nodes` of the wrong length.
pub fn simulate_electro_thermal<T: Clone>(
    c: &Circuit,
    devices: &[DeviceSpec],
    junction: &CircuitJunction,
    simulate: &mut dyn FnMut(&Circuit) -> Result<SimulationOutput<T>>,
) -> Result<CircuitElectroThermal<T>> {
    let nd = devices.len();
    let mut pass = |t: &[f64]| -> Result<Pass<T>> {
        let mut circuit = c.clone();
        apply_junction_temperatures(&mut circuit, devices, t)?;
        let (w, window, extra) = simulate(&circuit)?;
        let (l, el) = circuit_losses_with_elements(&circuit, &w, window, devices, t)?;
        Ok((circuit, w, window, extra, l, el))
    };
    let (t_j, node_temperatures, iterations, last) = match junction {
        CircuitJunction::Fixed(t) => (vec![*t; nd], Vec::new(), 0, None),
        CircuitJunction::Coupled(th) => {
            if th.device_nodes.len() != nd {
                return Err(Error::InvalidParameter(format!(
                    "device_nodes needs {nd} thermal nodes, got {}",
                    th.device_nodes.len()
                )));
            }
            if nd == 0 {
                (Vec::new(), Vec::new(), 0, None)
            } else {
                // The iteration's last loss evaluation is at a temperature within `tol` of
                // its result (the result is recomputed from those losses); keep that pass and
                // report its temperatures, so that losses and T_j belong to one simulation
                // and the circuit is not simulated once more.
                let mut last: Option<(Vec<f64>, Pass<T>)> = None;
                let r = solve_network_coupled(
                    &th.network,
                    &th.device_nodes,
                    |t| {
                        let p = pass(t)?;
                        let losses = p.4.devices.iter().map(|d| d.losses.total()).collect();
                        last = Some((t.to_vec(), p));
                        Ok(losses)
                    },
                    th.t_ambient,
                    &th.options,
                )?;
                let tol = th.options.tol;
                match last {
                    Some((t, p))
                        if t.len() == r.t_j.len()
                            && t.iter().zip(&r.t_j).all(|(a, b)| (a - b).abs() <= tol) =>
                    {
                        (t, r.node_temperatures, r.iterations, Some(p))
                    }
                    _ => (r.t_j, r.node_temperatures, r.iterations, None),
                }
            }
        }
    };
    let (circuit, waveforms, window, extra, losses, element_losses) = match last {
        Some(p) => p,
        None => pass(&t_j)?,
    };
    let node_temperatures = match junction {
        CircuitJunction::Coupled(th) if nd > 0 => {
            // Node temperatures of the losses actually reported.
            let mut heat = vec![0.0; th.network.node_count()];
            for (k, d) in losses.devices.iter().enumerate() {
                heat[th.device_nodes[k]] += d.losses.total();
            }
            th.network.temperatures(&heat, th.t_ambient)?
        }
        _ => node_temperatures,
    };
    Ok(CircuitElectroThermal {
        circuit,
        waveforms,
        window,
        extra,
        losses,
        element_losses,
        t_j,
        node_temperatures,
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{NodeId, Pwm, SwitchingOptions, Waveform};
    use crate::losses::{DiodeParams, EnergyScaling, MosfetParams};

    /// Duty cycle of the test gates (dimensionless).
    const D: f64 = 0.6;

    /// Gate at 1 kHz with duty [`D`]; the runs cover whole periods, so the on-segment
    /// integrals are D times the on-state values.
    fn on() -> Pwm {
        Pwm::new(1e3, D)
    }

    fn fet(r_25: f64, tc: f64) -> MosfetParams {
        MosfetParams {
            r_ds_on_25: r_25,
            r_ds_on_tc: tc,
            e_on_ref: 0.0,
            e_off_ref: 0.0,
            i_ref: 1.0,
            v_ref: 1.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        }
    }

    fn transient(t_stop: f64) -> impl FnMut(&Circuit) -> Result<(SwitchingResult, (f64, f64), ())> {
        move |c: &Circuit| {
            let opts = SwitchingOptions::new(t_stop, t_stop / 50.0);
            let w = c.switching_transient(&opts, None)?;
            Ok((w, (0.0, t_stop), ()))
        }
    }

    /// V source, load resistor R_L and a MOSFET (duty D) with R(T) = R_25·(1 + α(T − 25)),
    /// R_th,ja to ambient. Expected values from an independent bisection on the scalar fixed
    /// point T = T_a + R_th·D·V²·R(T)/(R_L + R(T))² (the waveform depends on R(T), so this
    /// checks that the circuit is re-simulated at every iterate).
    #[test]
    fn mosfet_series_circuit_matches_scalar_fixed_point() {
        let (v, r_l, r_25, alpha, r_th, t_a) = (10.0, 0.5, 0.1, 0.01, 2.0, 40.0);
        let mut c = Circuit::new();
        let n1 = c.add_node("in");
        let n2 = c.add_node("d");
        c.voltage_source("V1", n1, NodeId::GROUND, Waveform::Dc { value: v });
        c.resistor("RL", n1, n2, r_l);
        c.switch("M1", n2, NodeId::GROUND, 0.0, 1e9, on());
        let devices = vec![DeviceSpec {
            name: "M1".into(),
            switch: Some(("M1".into(), SwitchModel::Mosfet(fet(r_25, alpha)))),
            diode: None,
            v_commutation: None,
            c_oss: 0.0,
        }];
        let mut net = ThermalNetwork::new(1);
        net.add_resistance(Some(0), None, r_th).unwrap();
        let junction = CircuitJunction::Coupled(CircuitThermal {
            network: net,
            device_nodes: vec![0],
            t_ambient: t_a,
            options: FixedPointOptions {
                tol: 1e-9,
                ..FixedPointOptions::default()
            },
        });
        let r = simulate_electro_thermal(&c, &devices, &junction, &mut transient(5e-3)).unwrap();
        // Independent reference: bisection on g(T) = T_a + R_th·P(T) − T.
        let p = |t: f64| {
            let r = r_25 * (1.0 + alpha * (t - 25.0));
            D * v * v * r / ((r_l + r) * (r_l + r))
        };
        let (mut lo, mut hi) = (t_a, 400.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if t_a + r_th * p(mid) - mid > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t_ref = 0.5 * (lo + hi);
        assert!((r.t_j[0] - t_ref).abs() < 1e-6, "{} vs {t_ref}", r.t_j[0]);
        let p_ref = p(t_ref);
        let p_sim = r.losses.devices[0].losses.conduction;
        assert!((p_sim - p_ref).abs() < 1e-6 * p_ref, "{p_sim} vs {p_ref}");
        assert_eq!(r.losses.devices[0].losses.switching, 0.0);
        assert!(r.iterations > 1);
        // The node temperature of the junction is the junction temperature.
        assert!((r.node_temperatures[0] - r.t_j[0]).abs() < 1e-6);
        // The returned circuit carries R_DS(on)(T_j).
        let ElementKind::Switch { r_on, .. } = r.circuit.elements[2].kind else {
            panic!("switch expected")
        };
        assert!((r_on - r_25 * (1.0 + alpha * (t_ref - 25.0))).abs() < 1e-9);
    }

    /// DC current I through a diode with V_F0(T) = V0 + β(T − T_ref), r_F(T) = r·(1 + γ(T −
    /// T_ref)), fixed T_j: P = V_F0(T_j)·I + r_F(T_j)·I² (closed form).
    #[test]
    fn diode_at_fixed_temperature_is_closed_form() {
        let i = 5.0;
        let d = DiodeParams {
            t_j_ref: 25.0,
            v_f0_ref: 0.8,
            v_f0_tc: -2e-3,
            r_f_ref: 0.02,
            r_f_tc: 0.004,
            e_rec_ref: 0.0,
            recovery: None,
            e_scaling: EnergyScaling::linear(1.0, 1.0, 25.0),
        };
        let mut c = Circuit::new();
        let n1 = c.add_node("a");
        c.current_source("I1", NodeId::GROUND, n1, Waveform::Dc { value: i });
        c.diode("D1", n1, NodeId::GROUND, 0.0, 1e9, 0.0);
        let devices = vec![DeviceSpec {
            name: "D1".into(),
            switch: None,
            diode: Some(("D1".into(), d)),
            v_commutation: None,
            c_oss: 0.0,
        }];
        let t_j = 100.0;
        let r = simulate_electro_thermal(
            &c,
            &devices,
            &CircuitJunction::Fixed(t_j),
            &mut transient(1e-3),
        )
        .unwrap();
        let v0 = 0.8 - 2e-3 * (t_j - 25.0);
        let r_f = 0.02 * (1.0 + 0.004 * (t_j - 25.0));
        let p_ref = v0 * i + r_f * i * i;
        let p = r.losses.devices[0].losses.conduction;
        assert!((p - p_ref).abs() < 1e-9 * p_ref, "{p} vs {p_ref}");
        assert_eq!(r.t_j, vec![t_j]);
        assert_eq!(r.iterations, 0);
        assert!(r.node_temperatures.is_empty());
    }

    /// Two devices on one heat sink: T_s = T_a + R_sa·(P1 + P2), T_j,k = T_s + R_jc,k·P_k with
    /// temperature-independent losses (TC = 0) of switches (duty D) in series with a resistor
    /// R_s across a DC source: P_k = D·V_k²·R_k/(R_s + R_k)² (closed form, no iteration
    /// needed for the expected value).
    #[test]
    fn shared_heatsink_network_is_superposition() {
        let (v1, v2, r_s, r1, r2) = (4.0, 6.0, 1.0, 0.05, 0.2);
        let (r_jc1, r_jc2, r_sa, t_a) = (1.5, 3.0, 0.8, 25.0);
        let mut c = Circuit::new();
        for (k, v) in [(1, v1), (2, v2)] {
            let a = c.add_node(&format!("a{k}"));
            let b = c.add_node(&format!("b{k}"));
            c.voltage_source(
                &format!("V{k}"),
                a,
                NodeId::GROUND,
                Waveform::Dc { value: v },
            );
            c.resistor(&format!("R{k}"), a, b, r_s);
            c.switch(&format!("S{k}"), b, NodeId::GROUND, 0.0, 1e9, on());
        }
        let dev = |n: &str, r: f64| DeviceSpec {
            name: n.into(),
            switch: Some((n.into(), SwitchModel::Mosfet(fet(r, 0.0)))),
            diode: None,
            v_commutation: None,
            c_oss: 0.0,
        };
        let devices = vec![dev("S1", r1), dev("S2", r2)];
        // Nodes: 0, 1 junctions, 2 sink.
        let mut net = ThermalNetwork::new(3);
        net.add_resistance(Some(0), Some(2), r_jc1).unwrap();
        net.add_resistance(Some(1), Some(2), r_jc2).unwrap();
        net.add_resistance(Some(2), None, r_sa).unwrap();
        let junction = CircuitJunction::Coupled(CircuitThermal {
            network: net,
            device_nodes: vec![0, 1],
            t_ambient: t_a,
            options: FixedPointOptions::default(),
        });
        let r = simulate_electro_thermal(&c, &devices, &junction, &mut transient(5e-3)).unwrap();
        let p = |v: f64, r: f64| D * v * v * r / ((r_s + r) * (r_s + r));
        let (p1, p2) = (p(v1, r1), p(v2, r2));
        let t_s = t_a + r_sa * (p1 + p2);
        assert!(
            (r.node_temperatures[2] - t_s).abs() < 1e-6,
            "{} vs {t_s}",
            r.node_temperatures[2]
        );
        assert!((r.t_j[0] - (t_s + r_jc1 * p1)).abs() < 1e-6);
        assert!((r.t_j[1] - (t_s + r_jc2 * p2)).abs() < 1e-6);
    }

    #[test]
    fn wrong_element_kind_is_rejected() {
        let mut c = Circuit::new();
        let n1 = c.add_node("a");
        c.resistor("R1", n1, NodeId::GROUND, 1.0);
        let devices = vec![DeviceSpec {
            name: "R1".into(),
            switch: Some(("R1".into(), SwitchModel::Mosfet(fet(0.1, 0.0)))),
            diode: None,
            v_commutation: None,
            c_oss: 0.0,
        }];
        assert!(apply_junction_temperatures(&mut c, &devices, &[25.0]).is_err());
        assert!(apply_junction_temperatures(&mut c, &devices, &[]).is_err());
    }
}
