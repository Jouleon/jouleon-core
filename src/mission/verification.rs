//! Verification of the transient thermal integrator and the mission simulation (V20-CORE-01)
//! against closed forms and the ASTM E1049-85 worked example. No expected value comes from
//! running the code under test; each derivation is written next to its test.

use super::*;
use crate::thermal::{
    Cauer, CauerElement, Foster, FosterElement, HeatsinkDevice, SharedHeatsink, ThermalNetwork,
    ThermalScheme,
};

/// A profile without channels, `duration` s long, `repeat` = 1.
fn flat(duration: f64) -> LoadProfile {
    LoadProfile::new(
        vec![],
        vec![0.0, duration],
        vec![vec![], vec![]],
        Interpolation::Step,
        1,
    )
    .unwrap()
}

fn opts(h_max: f64, t_a: f64) -> MissionOptions {
    MissionOptions {
        h_max,
        t_ambient: Ambient::Constant(t_a),
        ..MissionOptions::default()
    }
}

fn constant(p: f64) -> impl FnMut(f64, &[f64], &[f64]) -> Result<Vec<f64>> {
    move |_, _, _| Ok(vec![p])
}

fn single_rc_cauer(r: f64, tau: f64) -> Cauer {
    Cauer::new(vec![CauerElement { r, c: tau / r }]).unwrap()
}

/// Largest |T_j − T_a − P·z(t)| over the recorded samples, in K.
fn max_step_error(res: &MissionResult, t_a: f64, p: f64, z: impl Fn(f64) -> f64) -> f64 {
    res.time
        .iter()
        .zip(&res.t_j[0])
        .map(|(&t, &tj)| (tj - t_a - p * z(t)).abs())
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------------------------
// Acceptance 1: single RC power step, T(t) = T_a + P·R·(1 − e^{−t/τ})
// ---------------------------------------------------------------------------------------------

#[test]
fn single_rc_step_exact_and_implicit() {
    let (r, tau, p, t_a) = (2.0, 0.5, 10.0, 40.0);
    let z = |t: f64| r * (1.0 - (-t / tau).exp());
    let scale = p * r; // final rise, 20 K

    // Exact updates (Foster chain; network with the exponential scheme): 1e-9 relative to the
    // final rise, floating point only. h = 0.013 s does not divide the run on purpose.
    let mut f =
        ThermalTransient::foster(&Foster::new(vec![FosterElement { r, tau }]).unwrap()).unwrap();
    let res = simulate_mission(&flat(3.0), &mut f, constant(p), &opts(0.013, t_a)).unwrap();
    assert!(max_step_error(&res, t_a, p, z) < 1e-9 * scale);
    let mut c =
        ThermalTransient::cauer(&single_rc_cauer(r, tau), ThermalScheme::Exponential).unwrap();
    let res = simulate_mission(&flat(3.0), &mut c, constant(p), &opts(0.013, t_a)).unwrap();
    assert!(max_step_error(&res, t_a, p, z) < 1e-9 * scale);

    // Trapezoidal at h = τ/100: issue tolerance 1e-3 relative (the local error constant
    // (h/τ)²/12 ≈ 8e-6 makes it pass by far).
    let mut c =
        ThermalTransient::cauer(&single_rc_cauer(r, tau), ThermalScheme::Trapezoidal).unwrap();
    let res = simulate_mission(&flat(3.0), &mut c, constant(p), &opts(tau / 100.0, t_a)).unwrap();
    assert!(max_step_error(&res, t_a, p, z) < 1e-3 * scale);

    // Backward Euler is first order: at h = τ/100 its error is about (h/2τ)·max(x·e^{−x})
    // ≈ 1.8e-3 of the final rise (x = t/τ), above 1e-3, so the 1e-3 check uses h = τ/1000
    // (expected error ≈ 1.8e-4).
    let mut c =
        ThermalTransient::cauer(&single_rc_cauer(r, tau), ThermalScheme::BackwardEuler).unwrap();
    let res = simulate_mission(&flat(3.0), &mut c, constant(p), &opts(tau / 1000.0, t_a)).unwrap();
    assert!(max_step_error(&res, t_a, p, z) < 1e-3 * scale);
}

// ---------------------------------------------------------------------------------------------
// Acceptance 2: periodic square load, periodic steady state
// ---------------------------------------------------------------------------------------------

/// Square load P for t_on, 0 for T − t_on on one RC. Periodic steady state (superposition of
/// the geometric series of the period responses):
///   ΔT_max = P·R·(1 − e^{−t_on/τ}) / (1 − e^{−T/τ}),   ΔT_min = ΔT_max·e^{−(T − t_on)/τ}.
/// 40 periods of T = τ leave a start-up residue e^{−40} ≈ 4e-18.
#[test]
fn periodic_square_load_steady_state() {
    let (r, tau, p, t_a, t_on, period): (f64, f64, f64, f64, f64, f64) =
        (1.0, 1.0, 10.0, 25.0, 0.3, 1.0);
    let dt_max = p * r * (1.0 - (-t_on / tau).exp()) / (1.0 - (-period / tau).exp());
    let dt_min = dt_max * (-(period - t_on) / tau).exp();
    let profile = LoadProfile::new(
        vec!["on".into()],
        vec![0.0, t_on, period],
        vec![vec![1.0], vec![0.0], vec![0.0]],
        Interpolation::Step,
        40,
    )
    .unwrap();
    let loss = |_: f64, op: &[f64], _: &[f64]| Ok(vec![p * op[0]]);
    let models = [
        (
            ThermalTransient::foster(&Foster::new(vec![FosterElement { r, tau }]).unwrap())
                .unwrap(),
            1e-9,
        ),
        (
            ThermalTransient::cauer(&single_rc_cauer(r, tau), ThermalScheme::Exponential).unwrap(),
            1e-9,
        ),
        // Trapezoidal at h = τ/100: 1e-3 relative (acceptance 1 tolerance for implicit schemes).
        (
            ThermalTransient::cauer(&single_rc_cauer(r, tau), ThermalScheme::Trapezoidal).unwrap(),
            1e-3,
        ),
    ];
    for (mut model, tol) in models {
        let res = simulate_mission(&profile, &mut model, loss, &opts(0.01, t_a)).unwrap();
        // Global maximum = last period's maximum (the envelope rises monotonically).
        assert!(
            (res.t_j_max[0] - t_a - dt_max).abs() < tol * dt_max,
            "max {} vs {}",
            res.t_j_max[0] - t_a,
            dt_max
        );
        let last_min = res
            .time
            .iter()
            .zip(&res.t_j[0])
            .filter(|(t, _)| **t >= 39.0 - 1e-9)
            .map(|(_, &tj)| tj)
            .fold(f64::INFINITY, f64::min);
        assert!((last_min - t_a - dt_min).abs() < tol * dt_max);
        // Rainflow: every converged period is one full cycle of range ΔT_max − ΔT_min
        // (start-up residue of period k ≈ ΔT·e^{−k·T/τ} < 1e-6 K from k ≈ 17 on, so at least
        // 40 − 18 = 22 periods match to 1e-6 K)
        // (rising envelope: Y = (p_k, v_k) never contains the start point, see rainflow.rs).
        let full: f64 = res.cycles[0]
            .iter()
            .filter(|c| c.count == 1.0 && (c.range - (dt_max - dt_min)).abs() < 1e-6 + tol * dt_max)
            .map(|c| c.count)
            .sum();
        assert!(full >= 22.0, "{full} converged full cycles");
        // Energy: 40 periods · P · t_on = 120 J.
        assert!((res.energy[0] - 120.0).abs() < 1e-9);
    }
}

// ---------------------------------------------------------------------------------------------
// Acceptance 3: energy balance ∫P dt = stored heat + heat to ambient
// ---------------------------------------------------------------------------------------------

/// Three capacitive nodes: 0 –0.5 K/W– 1 –0.3 K/W– 2 –0.8 K/W– ambient, 1 –4 K/W– ambient,
/// C = [0.5, 2, 10] J/K, square 20 W at node 0 (0.2 s of 0.5 s, 6 periods), T_a = 25 °C.
/// Heat balance of the whole network (internal flows cancel):
///   ∫P dt = Σ C_i·(T_i(end) − T_a) + ∫ [(T_2 − T_a)/0.8 + (T_1 − T_a)/4] dt,
/// the last integral by quadrature of the recorded node temperatures (trapezoidal rule for the
/// trapezoidal scheme and right-point rule for backward Euler, which close the discrete
/// balance to rounding; trapezoidal rule at h = 1e-4 s for the exact scheme, quadrature error
/// about (h/τ_min)²/12 ≈ 1e-7 with τ_min ≈ 0.1 s).
#[test]
fn energy_balance() {
    let caps = [0.5, 2.0, 10.0];
    let mut net = ThermalNetwork::new(3);
    net.add_resistance(Some(0), Some(1), 0.5).unwrap();
    net.add_resistance(Some(1), Some(2), 0.3).unwrap();
    net.add_resistance(Some(2), None, 0.8).unwrap();
    net.add_resistance(Some(1), None, 4.0).unwrap();
    for (i, c) in caps.iter().enumerate() {
        net.add_capacitance(i, *c).unwrap();
    }
    let profile = LoadProfile::new(
        vec!["on".into()],
        vec![0.0, 0.2, 0.5],
        vec![vec![1.0], vec![0.0], vec![0.0]],
        Interpolation::Step,
        6,
    )
    .unwrap();
    let t_a = 25.0;
    let e_in = 20.0 * 0.2 * 6.0;
    for (scheme, h, right_point) in [
        (ThermalScheme::Trapezoidal, 5e-3, false),
        (ThermalScheme::BackwardEuler, 5e-3, true),
        (ThermalScheme::Exponential, 1e-4, false),
    ] {
        let mut tt = ThermalTransient::network(&net, &[0], scheme).unwrap();
        let o = MissionOptions {
            record_nodes: true,
            ..opts(h, t_a)
        };
        let res =
            simulate_mission(&profile, &mut tt, |_, op, _| Ok(vec![20.0 * op[0]]), &o).unwrap();
        assert!((res.energy[0] - e_in).abs() < 1e-12 * e_in);
        let nt = &res.node_temperatures;
        let stored: f64 = (0..3)
            .map(|i| caps[i] * (nt[i][nt[i].len() - 1] - t_a))
            .sum();
        let flow = |k: usize| (nt[2][k] - t_a) / 0.8 + (nt[1][k] - t_a) / 4.0;
        let diss: f64 = (1..res.time.len())
            .map(|k| {
                let dt = res.time[k] - res.time[k - 1];
                if right_point {
                    dt * flow(k)
                } else {
                    0.5 * dt * (flow(k) + flow(k - 1))
                }
            })
            .sum();
        assert!(
            (e_in - stored - diss).abs() < 1e-6 * e_in,
            "{scheme:?}: in {e_in} J, stored {stored} J, to ambient {diss} J"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Acceptance 4: ASTM E1049-85 rainflow example
// ---------------------------------------------------------------------------------------------

/// ASTM E1049-85 (2017) §5.4.4, Fig. 6: load history A…I = −2, 1, −3, 5, −1, 3, −4, 4, −2.
/// The standard's result table (Fig. 6(d)): range 3: 0.5, range 4: 1.5, range 6: 0.5,
/// range 8: 1.0, range 9: 0.5 cycles (ranges 5, 7, 10: 0). Counting order by hand with the
/// three-point rules: A-B ½ (3), B-C ½ (4), E-F 1 (4), C-D ½ (8), then the residue D-G ½ (9),
/// G-H ½ (8), H-I ½ (6).
#[test]
fn astm_e1049_rainflow_example() {
    let history = [-2.0, 1.0, -3.0, 5.0, -1.0, 3.0, -4.0, 4.0, -2.0];
    let cycles = rainflow(&history).unwrap();
    let want = [
        (3.0, -0.5, 0.5),
        (4.0, -1.0, 0.5),
        (4.0, 1.0, 1.0),
        (8.0, 1.0, 0.5),
        (9.0, 0.5, 0.5),
        (8.0, 0.0, 0.5),
        (6.0, 1.0, 0.5),
    ];
    assert_eq!(cycles.len(), want.len());
    for (c, (range, mean, count)) in cycles.iter().zip(want) {
        assert_eq!((c.range, c.mean, c.count), (range, mean, count));
    }
    // Histogram of the standard.
    for (range, total) in [(3.0, 0.5), (4.0, 1.5), (6.0, 0.5), (8.0, 1.0), (9.0, 0.5)] {
        let n: f64 = cycles
            .iter()
            .filter(|c| c.range == range)
            .map(|c| c.count)
            .sum();
        assert_eq!(n, total, "range {range}");
    }
    // Intermediate points on monotone runs do not change the result.
    let dense = [
        -2.0, 0.0, 1.0, -3.0, 5.0, 2.0, -1.0, 3.0, -4.0, 4.0, 4.0, -2.0,
    ];
    assert_eq!(rainflow(&dense).unwrap(), cycles);
}

// ---------------------------------------------------------------------------------------------
// Acceptance 5: multi-element Foster vs Foster::z_th; Cauer vs its Foster form
// ---------------------------------------------------------------------------------------------

#[test]
fn multi_element_foster_matches_z_th() {
    let f = Foster::new(vec![
        FosterElement { r: 0.05, tau: 1e-3 },
        FosterElement { r: 0.2, tau: 0.05 },
        FosterElement { r: 0.5, tau: 2.0 },
    ])
    .unwrap();
    let (p, t_a) = (80.0, 60.0);
    let mut tt = ThermalTransient::foster(&f).unwrap();
    let res = simulate_mission(&flat(10.0), &mut tt, constant(p), &opts(7e-3, t_a)).unwrap();
    // Z_th(t) = Σ R_i·(1 − e^{−t/τ_i}), floating point only.
    assert!(max_step_error(&res, t_a, p, |t| f.z_th(t)) < 1e-9 * p * f.r_th());
}

/// The Cauer ladder C_1 = 2/3 J/K, R_1 = 9/5 K/W, C_2 = 25/3 J/K, R_2 = 1/5 K/W is the
/// hand-derived continued fraction of the Foster network {1 K/W, 1 s} + {1 K/W, 2 s}
/// (tests/thermal_verification.rs), so its step response is
/// Z_th(t) = (1 − e^{−t}) + (1 − e^{−t/2}) K/W.
#[test]
fn cauer_step_response_matches_foster_form() {
    let cauer = Cauer::new(vec![
        CauerElement {
            r: 9.0 / 5.0,
            c: 2.0 / 3.0,
        },
        CauerElement {
            r: 1.0 / 5.0,
            c: 25.0 / 3.0,
        },
    ])
    .unwrap();
    let z = |t: f64| (1.0 - (-t).exp()) + (1.0 - (-t / 2.0).exp());
    let (p, t_a) = (5.0, 25.0);
    let err = |scheme, h| {
        let mut tt = ThermalTransient::cauer(&cauer, scheme).unwrap();
        let res = simulate_mission(&flat(6.0), &mut tt, constant(p), &opts(h, t_a)).unwrap();
        max_step_error(&res, t_a, p, z) / (2.0 * p)
    };
    assert!(err(ThermalScheme::Exponential, 0.03) < 1e-9);
    // Implicit schemes: 1e-3 relative at τ_min/100 (trapezoidal) and τ_min/1000 (backward
    // Euler, first order, see single_rc_step_exact_and_implicit).
    let tr = err(ThermalScheme::Trapezoidal, 0.01);
    let be = err(ThermalScheme::BackwardEuler, 0.001);
    assert!(
        tr < 1e-3 && be < 1e-3,
        "trapezoidal {tr}, backward Euler {be}"
    );
    // Convergence order (dt study): halving h divides the error by 2^p, p = 2 and 1.
    let tr_ratio = err(ThermalScheme::Trapezoidal, 0.02) / tr;
    let be_ratio = err(ThermalScheme::BackwardEuler, 0.002) / be;
    assert!(
        (3.6..4.4).contains(&tr_ratio),
        "trapezoidal ratio {tr_ratio}"
    );
    assert!(
        (1.8..2.2).contains(&be_ratio),
        "backward Euler ratio {be_ratio}"
    );
}

// ---------------------------------------------------------------------------------------------
// Further checks: shared heat sink, ambient over time, linear profile, coupling, control
// ---------------------------------------------------------------------------------------------

/// Two devices on a heat sink with capacity (τ_sink ≈ R_sa·C_sink = 25 s); after 1000 s the
/// state is the steady state of the hand calculation in network.rs: T_j = [62, 65] °C,
/// T_s = 55 °C (residue e^{−1000/25·…} far below 1e-12).
#[test]
fn shared_heatsink_reaches_hand_steady_state() {
    let dev = |r_jc: f64, r_cs: f64| HeatsinkDevice {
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
    };
    let hs = SharedHeatsink {
        devices: vec![dev(0.5, 0.2), dev(0.4, 0.1)],
        r_sink_ambient: 0.5,
    };
    let mut tt = ThermalTransient::shared_heatsink(&hs, 50.0, ThermalScheme::Exponential).unwrap();
    let o = MissionOptions {
        record_every: 100,
        record_nodes: true,
        ..opts(1.0, 40.0)
    };
    let res = simulate_mission(&flat(1000.0), &mut tt, |_, _, _| Ok(vec![10.0, 20.0]), &o).unwrap();
    let last = res.time.len() - 1;
    assert_eq!(res.time[last], 1000.0);
    assert!((res.t_j[0][last] - 62.0).abs() < 1e-9);
    assert!((res.t_j[1][last] - 65.0).abs() < 1e-9);
    assert!((res.node_temperatures[hs.sink_node()][last] - 55.0).abs() < 1e-9);
    assert!((res.node_temperatures[hs.case_node(0)][last] - 57.0).abs() < 1e-9);
    assert_eq!(res.time.len(), 11);
    // Mean loss over every recorded interval of constant losses is that loss.
    assert!(res.losses[1].iter().all(|&p| (p - 20.0).abs() < 1e-12));
}

/// Ambient step 20 → 30 °C at t = 1 s without losses. Network (one RC, τ = 0.5 s): the node
/// follows T = 30 − 10·e^{−(t−1)/τ} °C. Foster: T_j = T_a(t) at once (datasheet convention).
#[test]
fn ambient_from_profile_channel() {
    let profile = LoadProfile::new(
        vec!["t_ambient".into()],
        vec![0.0, 1.0, 4.0],
        vec![vec![20.0], vec![30.0], vec![30.0]],
        Interpolation::Step,
        1,
    )
    .unwrap();
    let o = MissionOptions {
        t_ambient: Ambient::Channel(0),
        h_max: 0.01,
        ..MissionOptions::default()
    };
    let mut tt =
        ThermalTransient::cauer(&single_rc_cauer(2.0, 0.5), ThermalScheme::Exponential).unwrap();
    let res = simulate_mission(&profile, &mut tt, constant(0.0), &o).unwrap();
    for (&t, &tj) in res.time.iter().zip(&res.t_j[0]) {
        let want = if t <= 1.0 {
            20.0
        } else {
            30.0 - 10.0 * (-(t - 1.0) / 0.5f64).exp()
        };
        assert!((tj - want).abs() < 1e-9, "t = {t}: {tj} vs {want}");
    }
    assert_eq!(res.t_ambient[0], 20.0);
    assert_eq!(*res.t_ambient.last().unwrap(), 30.0);
    let mut f =
        ThermalTransient::foster(&Foster::new(vec![FosterElement { r: 2.0, tau: 0.5 }]).unwrap())
            .unwrap();
    let res = simulate_mission(&profile, &mut f, constant(0.0), &o).unwrap();
    assert_eq!(*res.t_j[0].last().unwrap(), 30.0);
}

/// Ramp P = k·t (linear profile) on one RC: T − T_a = R·k·(t − τ·(1 − e^{−t/τ})).
/// The midpoint sample holds the step mean; the zero-mean deviation within a step leaves an
/// error of about R·k·h²/(12·τ) = 8.3e-5 K for R = 1 K/W, k = 10 W/s, τ = 1 s, h = 0.01 s
/// (sum of the per-step residues k·h³/12·R/τ² over τ/h steps); the check allows 2e-4 K.
#[test]
fn linear_profile_ramp() {
    let profile = LoadProfile::new(
        vec!["p".into()],
        vec![0.0, 4.0],
        vec![vec![0.0], vec![40.0]],
        Interpolation::Linear,
        1,
    )
    .unwrap();
    let mut tt =
        ThermalTransient::foster(&Foster::new(vec![FosterElement { r: 1.0, tau: 1.0 }]).unwrap())
            .unwrap();
    let res = simulate_mission(
        &profile,
        &mut tt,
        |_, op, _| Ok(vec![op[0]]),
        &opts(0.01, 25.0),
    )
    .unwrap();
    for (&t, &tj) in res.time.iter().zip(&res.t_j[0]) {
        let want = 10.0 * (t - (1.0 - (-t).exp()));
        assert!((tj - 25.0 - want).abs() < 2e-4, "t = {t}");
    }
    // ∫ 10·t dt over 4 s = 80 J (midpoint rule is exact for a linear integrand).
    assert!((res.energy[0] - 80.0).abs() < 1e-9);
}

/// Temperature-dependent loss P = P_0·(1 + α·(T_j − T_a)) on one RC with T_a = 25 °C gives the
/// linear ODE τ·dθ/dt = −(1 − g)·θ + R·P_0 with g = R·P_0·α, so
/// θ(t) = R·P_0/(1 − g)·(1 − e^{−(1−g)·t/τ}). The losses are explicit per step (first order
/// in h): 1e-3 relative at h = τ/1000 and an error ratio ≈ 2 when halving h.
#[test]
fn electro_thermal_coupling_per_step() {
    let (r, tau, p0, alpha) = (1.0, 1.0, 20.0, 0.01);
    let g = r * p0 * alpha;
    let theta = |t: f64| r * p0 / (1.0 - g) * (1.0 - (-(1.0 - g) * t / tau).exp());
    let err = |h: f64| {
        let mut tt =
            ThermalTransient::foster(&Foster::new(vec![FosterElement { r, tau }]).unwrap())
                .unwrap();
        let res = simulate_mission(
            &flat(5.0),
            &mut tt,
            |_, _, tj| Ok(vec![p0 * (1.0 + alpha * (tj[0] - 25.0))]),
            &opts(h, 25.0),
        )
        .unwrap();
        res.time
            .iter()
            .zip(&res.t_j[0])
            .map(|(&t, &tj)| (tj - 25.0 - theta(t)).abs())
            .fold(0.0, f64::max)
            / (r * p0 / (1.0 - g))
    };
    let e = err(1e-3);
    assert!(e < 1e-3, "{e}");
    let ratio = err(2e-3) / e;
    assert!((1.8..2.2).contains(&ratio), "{ratio}");
}

#[test]
fn errors_cancel_and_runaway() {
    let f = Foster::new(vec![FosterElement { r: 1.0, tau: 1.0 }]).unwrap();
    let mut tt = ThermalTransient::foster(&f).unwrap();
    let o = opts(0.1, 25.0);
    // Wrong number of losses, non-finite loss, caller error passed through.
    assert!(simulate_mission(&flat(1.0), &mut tt, |_, _, _| Ok(vec![1.0, 2.0]), &o).is_err());
    assert!(simulate_mission(&flat(1.0), &mut tt, constant(f64::NAN), &o).is_err());
    assert_eq!(
        simulate_mission(
            &flat(1.0),
            &mut tt,
            |_, _, _| Err(Error::SingularMatrix),
            &o
        ),
        Err(Error::SingularMatrix)
    );
    // Bad options.
    for bad in [
        MissionOptions { h_max: 0.0, ..o },
        MissionOptions {
            record_every: 0,
            ..o
        },
        MissionOptions { max_steps: 5, ..o },
        MissionOptions {
            t_ambient: Ambient::Channel(0),
            ..o
        },
    ] {
        assert!(simulate_mission(&flat(1.0), &mut tt, constant(1.0), &bad).is_err());
    }
    // Cancel after 3 steps.
    let mut calls = 0;
    let r = simulate_mission_observed(&flat(1.0), &mut tt, constant(1.0), &o, &mut |pr| {
        calls += 1;
        assert_eq!(pr.steps, calls);
        assert_eq!(pr.steps_total, 10);
        if calls == 3 {
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r, Err(Error::Cancelled));
    // Runaway: g = R·P_0·α = 2 > 1 makes θ grow exponentially.
    let r = simulate_mission(
        &flat(100.0),
        &mut tt,
        |_, _, tj| Ok(vec![100.0 * (1.0 + 0.02 * (tj[0] - 25.0))]),
        &MissionOptions {
            t_j_max: 500.0,
            ..o
        },
    );
    assert!(matches!(r, Err(Error::ThermalRunaway { device: 0, .. })));
}

// ---------------------------------------------------------------------------------------------
// v2.10.0: attached one-node models (buck inductor) and the rainflow hysteresis option
// ---------------------------------------------------------------------------------------------

/// An attached RC node with constant loss P from ambient: T(t) = T_a + R·P·(1 − e^(−t/(RC)))
/// at every sample (the per-step update is the exact solution, so only rounding remains). The
/// main model is unaffected (one-way coupling): its source follows its own closed form.
#[test]
fn attached_node_rc_step_is_exact() {
    let (r, c, p, t_a) = (3.0, 4.0, 5.0, 30.0);
    let mut f =
        ThermalTransient::foster(&Foster::new(vec![FosterElement { r: 2.0, tau: 0.5 }]).unwrap())
            .unwrap();
    let att = [AttachedThermal {
        r_th: r,
        c_th: c,
        reference: AttachedReference::Ambient,
    }];
    let res = simulate_mission_attached(
        &flat(40.0),
        &mut f,
        &att,
        |_, _, t| {
            assert_eq!(t.len(), 2);
            Ok(vec![10.0, p])
        },
        &opts(0.07, t_a),
        &mut |_| Control::Continue,
    )
    .unwrap();
    assert_eq!(res.t_j.len(), 2);
    for (&t, &tl) in res.time.iter().zip(&res.t_j[1]) {
        let want = t_a + r * p * (1.0 - (-t / (r * c)).exp());
        assert!((tl - want).abs() < 1e-9 * r * p, "t = {t}: {tl} vs {want}");
    }
    for (&t, &tj) in res.time.iter().zip(&res.t_j[0]) {
        let want = t_a + 10.0 * 2.0 * (1.0 - (-t / 0.5).exp());
        assert!((tj - want).abs() < 1e-9 * 20.0);
    }
    assert!((res.energy[1] - p * 40.0).abs() < 1e-9 * p * 40.0);
    assert_eq!(res.cycles.len(), 2);
}

/// Massless attached node on the heat-sink node of a shared heat sink: T_L = T_s + R·P at every
/// step; at the steady state T_s = T_a + R_sa·(P_1 + P_2) (the inductor loss does not heat the
/// sink).
#[test]
fn attached_node_on_heatsink_reference() {
    let sink = SharedHeatsink {
        devices: vec![
            HeatsinkDevice {
                junction_case: Foster::new(vec![FosterElement { r: 0.5, tau: 0.01 }]).unwrap(),
                r_case_sink: 0.2,
            },
            HeatsinkDevice {
                junction_case: Foster::new(vec![FosterElement { r: 0.5, tau: 0.01 }]).unwrap(),
                r_case_sink: 0.2,
            },
        ],
        r_sink_ambient: 0.4,
    };
    let mut th = ThermalTransient::shared_heatsink(&sink, 0.0, ThermalScheme::Exponential).unwrap();
    // Node numbering of `SharedHeatsink::transient_network`: the sink is node 2n (n = 2).
    let sink_node = 4;
    let att = [AttachedThermal {
        r_th: 8.0,
        c_th: 0.0,
        reference: AttachedReference::Node(sink_node),
    }];
    let res = simulate_mission_attached(
        &flat(2.0),
        &mut th,
        &att,
        |_, _, _| Ok(vec![10.0, 20.0, 3.0]),
        &opts(0.01, 25.0),
        &mut |_| Control::Continue,
    )
    .unwrap();
    let t_s = 25.0 + 0.4 * 30.0;
    let last = *res.t_j[2].last().unwrap();
    assert!((last - (t_s + 8.0 * 3.0)).abs() < 1e-6, "{last}");
    // Out-of-range node and negative R are rejected.
    let bad = [AttachedThermal {
        r_th: 1.0,
        c_th: 0.0,
        reference: AttachedReference::Node(99),
    }];
    assert!(simulate_mission_attached(
        &flat(1.0),
        &mut th,
        &bad,
        |_, _, _| Ok(vec![0.0, 0.0, 0.0]),
        &opts(0.1, 25.0),
        &mut |_| Control::Continue
    )
    .is_err());
}

/// The hysteresis option removes swings below the threshold before counting: a square load
/// with a small ripple on top counts the ripple cycles only without the filter.
#[test]
fn rainflow_hysteresis_option() {
    let mut f =
        ThermalTransient::foster(&Foster::new(vec![FosterElement { r: 1.0, tau: 0.05 }]).unwrap())
            .unwrap();
    // Loss: 100 W / 0 W square with period 2 s, plus ±2 W at 10 Hz → ΔT ≈ 100 K cycles with
    // ≈ 1 K ripple cycles on top.
    let loss = |t: f64, _: &[f64], _: &[f64]| {
        let base: f64 = if (t % 2.0) < 1.0 { 100.0 } else { 0.0 };
        let ripple = if ((t * 10.0) % 1.0) < 0.5 { 2.0 } else { -2.0 };
        Ok(vec![(base + ripple).max(0.0)])
    };
    let plain = simulate_mission(&flat(10.0), &mut f, loss, &opts(0.01, 25.0)).unwrap();
    let o = MissionOptions {
        rainflow_hysteresis: 10.0,
        ..opts(0.01, 25.0)
    };
    let filtered = simulate_mission(&flat(10.0), &mut f, loss, &o).unwrap();
    let count = |c: &[RainflowCycle]| c.iter().map(|c| c.count).sum::<f64>();
    assert!(count(&plain.cycles[0]) > 40.0);
    // Five load periods: 4.5 big cycles in full + start/end half cycles.
    assert!(
        count(&filtered.cycles[0]) <= 6.0,
        "{}",
        count(&filtered.cycles[0])
    );
    assert!(filtered.cycles[0].iter().all(|c| c.range >= 10.0));
    assert!(simulate_mission(
        &flat(1.0),
        &mut f,
        loss,
        &MissionOptions {
            rainflow_hysteresis: -1.0,
            ..opts(0.1, 25.0)
        }
    )
    .is_err());
}
