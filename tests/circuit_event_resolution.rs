//! Smoothness of the one-period map Φ of a switched circuit near a steep rectifier turn-off.
//!
//! Within one switching sequence a piecewise-linear circuit maps the period start state
//! affinely to the period end state, Φ(x₀) = M·x₀ + b (product of the segment transition
//! matrices, Aprille & Trick, Proc. IEEE 60(1), 1972; Kundert, White, Sangiovanni-Vincentelli
//! 1990, ch. 5), so its second difference Φ(x + δ) − 2Φ(x) + Φ(x − δ) vanishes. The
//! integrated map adds the integration error, which changes discontinuously when a
//! perturbation changes a discrete decision of the engine; the second difference measures
//! that noise. Newton shooting needs it far below its steady-state tolerance
//! (`RESONANT_SS_TOL` = 1e-7 for the resonant templates).
//!
//! Case: the CLLC template (n = 1, Hillers et al. tank of `tests/resonant_converters.rs`)
//! with the small rectifier snubber k_snubber = 2.5e-5: the rectifier pair current reverses
//! at about 2e7 A/s next to the small snubber capacitor. Locating that zero crossing with
//! steps shorter than the round-off limit of the current (module docs of
//! `circuit::switching`, current resolution) put period-map jumps of about 3e-7 (scaled)
//! into Φ.

use jouleon_core::circuit::templates::{CllcTemplate, PeriodicTemplate, TemplateDevice};
use jouleon_core::circuit::SwitchingOptions;
use jouleon_core::topology::{CllcOperatingPoint, PowerDirection, RESONANT_SWITCHES};

#[test]
fn cllc_period_map_is_affine_within_one_switching_sequence() {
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
    // The options of the steady-state solve of `resonant_converters.rs` (h_max = T/400).
    let mut sw = SwitchingOptions::new(tc.period, tc.period / 400.0);
    sw.t_break = tc.period;
    let phi = |x: &[f64]| {
        let r = c.switching_transient(&sw, Some(x)).unwrap();
        (r.final_state, r.events.len())
    };
    // Close to the periodic state: start from the FHA state and integrate a few periods.
    let mut x = tc.x0.clone();
    for _ in 0..30 {
        x = phi(&x).0;
    }
    let (p0, n0) = phi(&x);
    let mut worst: f64 = 0.0;
    for j in 0..x.len() {
        for m in 1..=4 {
            let d = m as f64 * 1e-8 * x[j].abs().max(1.0);
            let mut xp = x.clone();
            xp[j] += d;
            let mut xm = x.clone();
            xm[j] -= d;
            let ((pp, np), (pm, nm)) = (phi(&xp), phi(&xm));
            assert_eq!((np, nm), (n0, n0), "the switching sequence must not change");
            for i in 0..x.len() {
                let second = (pp[i] - 2.0 * p0[i] + pm[i]).abs() / x[i].abs().max(1.0);
                worst = worst.max(second);
            }
        }
    }
    // Round-off of the integrated states is about 1e-13 here (scaled); before the current
    // resolution the second differences reached 3e-7.
    assert!(worst < 1e-9, "second difference of Φ: {worst:e} (scaled)");
}
