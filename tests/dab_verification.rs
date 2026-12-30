//! Verification of the dual active bridge (single phase shift), mode 1 and mode 3.
//!
//! Independent references:
//!
//! 1. **Time-domain integration in this test**: the inductor current of
//!    `L_s·di/dt = v_1(t) − n·v_2(t)` is integrated numerically from the two square-wave
//!    bridge voltages (no formula of the model), its constant fixed by the zero mean of the
//!    steady state (half-wave antisymmetry). Power, RMS current and the currents at the
//!    switching instants of this waveform are compared with the closed forms of
//!    `jouleon_core::topology::dab`.
//! 2. **Power equation** P = n·V_1·V_2·φ·(π − |φ|)/(2π²·f_sw·L_s) (M. N. Kheraluwala,
//!    R. W. Gascoigne, D. M. Divan, E. D. Baumann, "Performance characterization of a
//!    high-power dual active bridge DC-to-DC converter", IEEE Trans. Ind. Appl. 28(6), 1992),
//!    evaluated by hand.
//! 3. **Switching currents** i_L(0) = (n·V_2·(1 − 2|φ|/π) − V_1)/(4·f_sw·L_s) and
//!    i_L(φ) = (V_1·(2|φ|/π − 1) + n·V_2)/(4·f_sw·L_s) (F. Krismer, Diss. ETH Zürich
//!    No. 19177, 2010, ch. 2), hand values from a Python evaluation of these formulas.
//! 4. **Mode 1 against mode 3**: the switched circuit of `DabTemplate` (transformer element,
//!    phase-shifted PWM) solved to its periodic steady state by the shooting method.

use std::f64::consts::{FRAC_PI_6, PI};

use jouleon_core::circuit::templates::{
    simulate_periodic, DabTemplate, JunctionTemperature, PeriodicTemplate, TemplateDevice,
    DAB_SWITCH_NAMES,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::losses::MosfetParams;
use jouleon_core::topology::DabOperatingPoint;

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: got {got}, want {want} (rel. tol. {rel})"
    );
}

/// `example-sic-1200v` (generic example part).
fn sic() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 25e-3,
        r_ds_on_tc: 0.004,
        e_on_ref: 500e-6,
        e_off_ref: 150e-6,
        i_ref: 40.0,
        v_ref: 800.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

/// `example-gan-650v` (generic example part).
fn gan() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 50e-3,
        r_ds_on_tc: 0.010,
        e_on_ref: 15e-6,
        e_off_ref: 5e-6,
        i_ref: 15.0,
        v_ref: 400.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

fn fets() -> Vec<MosfetParams> {
    let mut v = vec![sic(); 4];
    v.extend(vec![gan(); 4]);
    v
}

fn op(v_out: f64, phase_shift: f64) -> DabOperatingPoint {
    DabOperatingPoint {
        v_in: 800.0,
        v_out,
        n: 2.0,
        l_s: 60e-6,
        phase_shift,
        f_sw: 100e3,
    }
}

/// Square wave ±1 with period `t`, +1 on [0, t/2).
fn square(time: f64, t: f64) -> f64 {
    if time.rem_euclid(t) < 0.5 * t {
        1.0
    } else {
        -1.0
    }
}

/// Numerical steady-state inductor current on `n` points (t_k = k·T/n): forward integration
/// of v_L/L_s with the voltage at the interval midpoint, then the mean removed.
fn integrated_current(o: &DabOperatingPoint, n: usize) -> Vec<f64> {
    let t = 1.0 / o.f_sw;
    let dt = t / n as f64;
    let t_phi = o.phase_shift / (2.0 * PI * o.f_sw);
    let mut i = 0.0;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        out.push(i);
        let tm = (k as f64 + 0.5) * dt;
        let v_l = o.v_in * square(tm, t) - o.n * o.v_out * square(tm - t_phi, t);
        i += v_l / o.l_s * dt;
    }
    let mean = out.iter().sum::<f64>() / n as f64;
    out.iter().map(|x| x - mean).collect()
}

#[test]
fn closed_forms_match_time_domain_integration() {
    let n = 1 << 17;
    for (v_out, phi) in [
        (400.0, FRAC_PI_6),
        (300.0, 0.2),
        (300.0, -0.2),
        (450.0, 1.2),
        (350.0, -PI / 2.0),
    ] {
        let o = op(v_out, phi);
        let i = integrated_current(&o, n);
        let t = 1.0 / o.f_sw;
        let dt = t / n as f64;
        // P = mean of v_1·i_L (sample at the interval midpoint between points).
        let p_num: f64 = (0..n)
            .map(|k| o.v_in * square((k as f64 + 0.5) * dt, t) * 0.5 * (i[k] + i[(k + 1) % n]))
            .sum::<f64>()
            / n as f64;
        let rms_num = (i.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
        let k_phi = ((o.phase_shift / (2.0 * PI)).rem_euclid(1.0) * n as f64).round() as usize;
        let c = o.currents().unwrap();
        let what = format!("V_2 = {v_out} V, φ = {phi} rad");
        // Discretisation error O(dt) at the switching edges: ~1e-5 relative at 2^17 points.
        close(o.p_out().unwrap(), p_num, 2e-4, &format!("P, {what}"));
        close(c.i_rms, rms_num, 2e-4, &format!("I_rms, {what}"));
        let scale = c.i_peak;
        assert!((c.i_0 - i[0]).abs() < 1e-4 * scale, "i(0), {what}");
        assert!(
            (c.i_phi - i[k_phi % n]).abs() < 1e-4 * scale,
            "i(φ), {what}"
        );
        let peak = i.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        close(c.i_peak, peak, 1e-4, &format!("peak, {what}"));
    }
}

#[test]
fn power_and_switching_currents_by_hand() {
    // Default DAB of the template registry: 800 V → 400 V, n = 2, L_s = 60 µH, 100 kHz,
    // φ = π/6. Kheraluwala: P = 2·800·400·(π/6)(5π/6)/(2π²·1e5·60e-6) = 200000/27 W.
    let o = op(400.0, FRAC_PI_6);
    close(o.p_out().unwrap(), 7407.407407407408, 1e-14, "P");
    // Lossless power balance: DC port currents P/V_1 = 250/27 A and P/V_2 = 500/27 A.
    close(o.i_in_avg().unwrap(), 250.0 / 27.0, 1e-14, "I_1");
    close(o.i_out_avg().unwrap(), 500.0 / 27.0, 1e-14, "I_2");
    // Krismer: i(0) = (800·(2/3) − 800)/24 = −100/9 A, i(φ) = (800·(−2/3) + 800)/24 = 100/9 A.
    let c = o.currents().unwrap();
    close(c.i_0, -100.0 / 9.0, 1e-14, "i(0)");
    close(c.i_phi, 100.0 / 9.0, 1e-14, "i(φ)");
    // Python evaluation of the same formulas for d = 0.75 (V_2 = 300 V), φ = 0.2 rad:
    let o = op(300.0, 0.2);
    let c = o.currents().unwrap();
    close(c.i_0, -11.51643219517124, 1e-13, "i(0), d = 0.75");
    close(c.i_phi, -4.089201517549455, 1e-13, "i(φ), d = 0.75");
    close(c.i_rms, 6.00701911835763, 1e-13, "I_rms, d = 0.75");
    close(o.p_out().unwrap(), 2384.365195642585, 1e-13, "P, d = 0.75");
    assert!(c.zvs_primary && !c.zvs_secondary);
    // Losses at 25 °C (Python): primary 0.45105348360392594 W conduction,
    // 4.3186620731892145 W switching (E_off at 11.516 A, 800 V); secondary
    // 3.6084278688314075 W conduction, 0.6133802276324183 W switching (E_on at 8.178 A,
    // 300 V).
    let l = o.losses(&fets(), &[25.0; 8]).unwrap();
    for s in &l.switches[..4] {
        close(
            s.losses.conduction,
            0.45105348360392594,
            1e-12,
            "P_c primary",
        );
        close(
            s.losses.switching,
            4.3186620731892145,
            1e-12,
            "P_sw primary",
        );
    }
    for s in &l.switches[4..] {
        close(
            s.losses.conduction,
            3.6084278688314075,
            1e-12,
            "P_c secondary",
        );
        close(
            s.losses.switching,
            0.6133802276324183,
            1e-12,
            "P_sw secondary",
        );
    }
}

/// The example parts with R_DS(on) divided by `r_div` (test parts with the same switching
/// energies, so that the resistive droop of the switched circuit becomes small).
fn fets_r(r_div: f64) -> Vec<MosfetParams> {
    fets()
        .into_iter()
        .map(|m| MosfetParams {
            r_ds_on_25: m.r_ds_on_25 / r_div,
            ..m
        })
        .collect()
}

/// Mode 3 of `o` with `switches` at 25 °C with the shooting method.
fn mode3(
    o: &DabOperatingPoint,
    switches: &[MosfetParams],
) -> jouleon_core::circuit::templates::PeriodicResult {
    let devices = switches
        .iter()
        .cloned()
        .map(|params| TemplateDevice::Mosfet {
            params,
            body_diode: None,
        })
        .collect();
    let t = DabTemplate::from_operating_point(o, devices).unwrap();
    let opts = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (400.0 * o.f_sw));
    simulate_periodic(
        &PeriodicTemplate::Dab(t),
        &JunctionTemperature::Fixed(25.0),
        &opts,
    )
    .unwrap()
}

/// Compares mode 1 and mode 3 of `o` with `switches`, relative tolerance `tol`.
fn compare_modes(o: &DabOperatingPoint, switches: &[MosfetParams], tol: f64) {
    let m1 = o.losses(switches, &[25.0; 8]).unwrap();
    let m3 = mode3(o, switches);
    let (v_out, phi) = (o.v_out, o.phase_shift);
    let what = format!("V_2 = {v_out} V, φ = {phi} rad");
    assert!(
        m3.losses.power.residual.abs() < 1e-3 * o.p_out().unwrap().abs(),
        "energy balance, {what}: {:?}",
        m3.losses.power
    );
    // Power into V_2 (absorbed, W) against P of mode 1 (lossless).
    close(
        m3.power("V_2").unwrap(),
        o.p_out().unwrap(),
        tol,
        &format!("P_2, {what}"),
    );
    let i_t = m3.current_stats("T").unwrap();
    close(i_t.rms, m1.currents.i_rms, tol, &format!("I_L,rms, {what}"));
    for (k, name) in DAB_SWITCH_NAMES.iter().enumerate() {
        let d3 = &m3.losses.devices[k];
        assert_eq!(&d3.name, name);
        let d1 = &m1.switches[k];
        close(
            d3.losses.conduction,
            d1.losses.conduction,
            tol,
            &format!("{name} conduction, {what}"),
        );
        close(
            d3.losses.switching,
            d1.losses.switching,
            tol,
            &format!("{name} switching, {what}"),
        );
        let s = m3.current_stats(name).unwrap();
        close(s.avg, d1.i_avg, 2.0 * tol, &format!("{name} I_avg, {what}"));
    }
}

#[test]
fn mode1_matches_mode3() {
    // Test parts with R_DS(on)/10: the remaining differences of the switched circuit are the
    // magnetizing current (L_m = 1000·L_s, peak V_1/(8·f·L_m) ≈ 0.017 A against 4…22 A
    // switched), the resistive droop (loop resistance ≈ 0.045 Ω referred to the primary,
    // R·T/(2·L_s) ≈ 0.4 % of the current over a half period) and the time step; 1 % covers
    // them.
    for (v_out, phi) in [
        (400.0, FRAC_PI_6),
        (300.0, 0.2),
        (300.0, -0.6),
        (450.0, 0.4),
    ] {
        compare_modes(&op(v_out, phi), &fets_r(10.0), 1e-2);
    }
}

#[test]
fn mode1_matches_mode3_with_example_parts() {
    // The example parts themselves: the loop resistance referred to the primary is
    // 2·25 mΩ + n²·2·50 mΩ = 0.45 Ω, and mode 1 (ideal switches in the waveform) neglects the
    // droop R·i/L_s it causes; over the flat top of the matched case (π − φ)/ω = 4.2 µs it is
    // 0.45 Ω·4.2 µs/60 µH ≈ 3 % of the current. Tolerance 4 % for that reason.
    compare_modes(&op(400.0, FRAC_PI_6), &fets(), 4e-2);
}

/// Mode 2 (brute-force integration over periods) reaches the steady state of the shooting
/// method from the template's initial guess: the magnetizing current, whose offset decays
/// only with L_m/R ≈ 0.13 s, starts at the estimate of the averaged winding voltage.
#[test]
fn brute_force_reaches_the_shooting_steady_state() {
    let o = op(400.0, FRAC_PI_6);
    let devices = fets()
        .into_iter()
        .map(|params| TemplateDevice::Mosfet {
            params,
            body_diode: None,
        })
        .collect();
    let t = DabTemplate::from_operating_point(&o, devices).unwrap();
    let opts = PeriodicOptions::new(PeriodicMode::BruteForce, 1.0 / (100.0 * o.f_sw));
    let r = simulate_periodic(
        &PeriodicTemplate::Dab(t.clone()),
        &JunctionTemperature::Fixed(25.0),
        &opts,
    )
    .unwrap();
    let opts = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (100.0 * o.f_sw));
    let s = simulate_periodic(
        &PeriodicTemplate::Dab(t),
        &JunctionTemperature::Fixed(25.0),
        &opts,
    )
    .unwrap();
    assert!(
        r.solution.period_integrations < 1000,
        "{}",
        r.solution.period_integrations
    );
    close(
        r.losses.total(),
        s.losses.total(),
        1e-5,
        "total loss, brute force",
    );
    for (a, b) in r.solution.x0.iter().zip(&s.solution.x0) {
        assert!((a - b).abs() < 1e-4, "steady state {a} A vs {b} A");
    }
}
