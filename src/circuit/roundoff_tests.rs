//! Round-off robustness of the adaptive transient (#359).
//!
//! Every LU factorisation in the solver is backward stable, but a different summation order
//! (or a fused multiply-add) changes the last bits of every solution. These tests perturb
//! every LU solution by up to a few ulp ([`super::lu::roundoff`]) and check that the runs that
//! once passed or failed with the rounding now give the same result to within their
//! tolerances:
//!
//! - the push-pull at the template's recommended options: the idle secondary half winding
//!   starts each period without current; its error limit was abs_tol (1e-9 A) against a
//!   round-off of about 1e-6 A from the 10 A of its transformer, and the run ended with
//!   `StepTooSmall` after the rectifier turn-on for some roundings;
//! - the CLLC rectifier turn-off of `tests/circuit_event_resolution.rs`: the round-off of the
//!   zero current at the located turn-off, times r_off, turned the diode pair on again (a late
//!   event, on one side or the other of the event depending on the rounding).
//!
//! The expected values are the unperturbed runs; the physics of both cases is verified
//! against closed forms in `tests/flyback_push_pull.rs` and `tests/resonant_converters.rs`.

use super::lu::roundoff;
use super::templates::{
    simulate_periodic, CllcTemplate, JunctionTemperature, PeriodicResult, PeriodicTemplate,
    PushPullTemplate, TemplateDevice,
};
use super::{PeriodicMode, SwitchingOptions};
use crate::losses::{DiodeParams, EnergyScaling, MosfetParams};
use crate::topology::{
    CllcOperatingPoint, PowerDirection, PushPullOperatingPoint, RESONANT_SWITCHES,
};

/// (seed, largest perturbation in ulp) of the perturbed runs.
const VARIANTS: [(u64, u64); 4] = [(1, 1), (2, 1), (3, 2), (4, 4)];

/// Push-pull of `tests/flyback_push_pull.rs` with the generic example MOSFETs and diodes
/// (not real parts), at the recommended shooting options with h_max = T/100.
fn push_pull_run() -> crate::Result<PeriodicResult> {
    let op = PushPullOperatingPoint {
        v_in: 24.0,
        v_out: 12.0,
        i_out: 10.0,
        n: 1.5,
        i_ripple: 2.0,
        f_sw: 100e3,
    };
    let fet = TemplateDevice::Mosfet {
        params: MosfetParams {
            r_ds_on_25: 0.02,
            r_ds_on_tc: 0.005,
            e_on_ref: 20e-6,
            e_off_ref: 10e-6,
            i_ref: 10.0,
            v_ref: 100.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: Default::default(),
        },
        body_diode: None,
    };
    let diode = TemplateDevice::Diode(DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.4,
        v_f0_tc: 0.0,
        r_f_ref: 0.01,
        r_f_tc: 0.0,
        e_rec_ref: 5e-6,
        recovery: None,
        e_scaling: EnergyScaling::linear(10.0, 100.0, 25.0),
    });
    let t = PeriodicTemplate::PushPull(PushPullTemplate::from_operating_point(
        &op,
        PushPullTemplate::nominal_c_out(&op)?,
        vec![fet.clone(), fet, diode.clone(), diode],
    )?);
    let o = t.recommended_options(PeriodicMode::Shooting, 1.0 / (100.0 * op.f_sw));
    simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o)
}

#[test]
fn push_pull_steady_state_does_not_depend_on_lu_rounding() {
    let r0 = push_pull_run().unwrap();
    let losses = |r: &PeriodicResult| -> Vec<f64> {
        r.losses.devices.iter().map(|d| d.losses.total()).collect()
    };
    let (p0, i0) = (losses(&r0), r0.current_stats("L_out").unwrap().avg);
    for (seed, ulps) in VARIANTS {
        let r = roundoff::with(seed, ulps, push_pull_run)
            .unwrap_or_else(|e| panic!("seed {seed}, {ulps} ulp: {e}"));
        // Shooting stops at loss_tol = 1e-4 between two periods (recommended options), so
        // two converged runs may differ by about that much: 3e-4 relative.
        for (p, q) in losses(&r).iter().zip(&p0) {
            assert!((p - q).abs() <= 3e-4 * q.abs(), "seed {seed}: {p} vs {q} W");
        }
        let i = r.current_stats("L_out").unwrap().avg;
        assert!(
            (i - i0).abs() <= 1e-6 * i0,
            "seed {seed}: ⟨i_L⟩ {i} vs {i0} A"
        );
    }
}

#[test]
fn cllc_rectifier_turn_off_does_not_depend_on_lu_rounding() {
    // Case of `tests/circuit_event_resolution.rs`.
    let op = CllcOperatingPoint {
        v_in: 400.0,
        v_out: 380.0,
        n: 1.0,
        l_r1: 30e-6,
        c_r1: 37.5e-9,
        l_r2: 30e-6,
        c_r2: 37.5e-9,
        l_m: 150e-6,
        f_sw: 162e3,
        direction: PowerDirection::Forward,
        c_oss: 0.0,
        t_dead: 0.0,
    };
    let ideal = vec![TemplateDevice::Resistive { r_on: 1e-6 }; RESONANT_SWITCHES];
    let mut t = CllcTemplate::from_operating_point(&op, ideal).unwrap();
    t.k_snubber = 2.5e-5;
    let tc = PeriodicTemplate::Cllc(t).build(&[25.0; 8]).unwrap();
    let c = &tc.circuit;
    let mut sw = SwitchingOptions::new(tc.period, tc.period / 400.0);
    sw.t_break = tc.period;
    let mut x = tc.x0.clone();
    for _ in 0..30 {
        x = c.switching_transient(&sw, Some(&x)).unwrap().final_state;
    }
    let r0 = c.switching_transient(&sw, Some(&x)).unwrap();
    assert_eq!(r0.late_events, 0);
    for (seed, ulps) in VARIANTS {
        let r = roundoff::with(seed, ulps, || c.switching_transient(&sw, Some(&x))).unwrap();
        assert_eq!(r.late_events, 0, "seed {seed}");
        assert_eq!(r.events.len(), r0.events.len(), "seed {seed}");
        // Same switching sequence: the period map differs by the perturbation carried
        // through about 1e3 steps (states up to 400 V): 1e-11 scaled, 100× the round-off
        // seen in the second differences of `tests/circuit_event_resolution.rs`.
        for (a, b) in r.final_state.iter().zip(&r0.final_state) {
            assert!(
                (a - b).abs() <= 1e-11 * b.abs().max(1.0),
                "seed {seed}: {a} vs {b}"
            );
        }
    }
}
