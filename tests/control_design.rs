//! Verification of the controller design ([`jouleon_core::circuit::control_design`]) against
//! two independent sources: an eigenvalue and finite-difference model in Python
//! (`tests/oracle/v38_control_design.py` of the umbrella repo jouleon/jouleon, which uses
//! neither the formulas nor the algorithms of the module) and the switched closed-loop
//! simulation, which knows nothing of the linear model.

mod common;

use common::assert_close;
use jouleon_core::circuit::{
    step_response, Circuit, Control, ControlGains, ControlLaw, ControlLoop, ControlPlant,
    ControlSample, ControlSignal, ControlTrace, DesignTarget, DutyOutput, NodeId, PlantKind,
    Progress, Pwm, StepWindow, SwitchingOptions, Waveform,
};
use jouleon_core::Result;

const G: NodeId = NodeId::GROUND;

fn go(_: Progress) -> Control {
    Control::Continue
}

/// 48 V to 12 V at 200 kHz, 4.7 µH, 200 µF, sampled once per period with one period of delay.
fn buck(i_out: f64) -> ControlPlant {
    let mut p = ControlPlant::new(PlantKind::Buck, 48.0, 12.0, i_out, 4.7e-6, 200e-6, 200e3);
    (p.r_l, p.r_esr) = (5e-3, 2e-3);
    p
}

/// 24 V to 48 V at 100 kHz, 22 µH, 220 µF.
fn boost(i_out: f64) -> ControlPlant {
    let mut p = ControlPlant::new(PlantKind::Boost, 24.0, 48.0, i_out, 22e-6, 220e-6, 100e3);
    (p.r_l, p.r_esr) = (10e-3, 10e-3);
    p
}

fn gains(kp: f64, ki: f64, kd: f64, t_f: f64) -> ControlGains {
    ControlGains { kp, ki, kd, t_f }
}

/// Figures of given gains against the Python oracle: duty cycle, crossover (Hz), phase margin
/// (°), gain margin, maximum sensitivity, deviation (V/A) and recovery time (s). The oracle
/// prints seven digits.
#[test]
fn figures_match_the_eigenvalue_model() {
    let mut two = ControlPlant::new(PlantKind::Buck, 12.0, 3.3, 5.0, 2.2e-6, 44e-6, 500e3);
    (two.r_l, two.r_esr) = (15e-3, 3e-3);
    // Two PWM periods per sample, three periods of delay: the duty changes inside a sample.
    (two.t_sample, two.t_delay) = (4e-6, 6e-6);
    let mut none = ControlPlant::new(PlantKind::Boost, 200.0, 400.0, 10.0, 300e-6, 470e-6, 50e3);
    (none.r_l, none.r_esr, none.t_delay) = (50e-3, 30e-3, 0.0);
    let cases = [
        (
            buck(20.0),
            gains(4e-3, 300.0, 6e-7, 2.5e-6),
            [
                0.252083333,
                7352.831,
                68.90014,
                5.710268,
                1.348909,
                0.08574275,
                1.85e-4,
            ],
        ),
        (
            buck(10.0),
            gains(1e-3, 40.0, 0.0, 0.0),
            [
                0.251041667,
                305.6962,
                91.794,
                2.81871,
                1.65244,
                0.1355573,
                1.295e-3,
            ],
        ),
        (
            two,
            gains(5e-3, 900.0, 3e-7, 2e-6),
            [
                0.28125, 1641.663, 87.9092, 3.291471, 1.601566, 0.1701753, 1.04e-4,
            ],
        ),
        (
            boost(5.0),
            gains(6e-3, 50.0, 2e-6, 5e-6),
            [
                0.502092087,
                2053.973,
                60.69934,
                6.376976,
                1.301104,
                0.2880235,
                7.8e-4,
            ],
        ),
        (
            none,
            gains(7e-3, 14.0, 5e-6, 1e-5),
            [
                0.502512627,
                1141.463,
                69.23665,
                19.53113,
                1.165819,
                0.2338151,
                3.8e-3,
            ],
        ),
    ];
    for (p, g, [d, f_c, pm, gm, m_s, dev, t]) in cases {
        let f = p.analyse(&g, p.i_out).unwrap();
        assert!(f.stable);
        assert_close(p.duty().unwrap(), d, 1e-8, 0.0);
        assert_close(f.f_crossover.unwrap(), f_c, 1e-6, 0.0);
        assert_close(f.phase_margin_deg.unwrap(), pm, 1e-6, 0.0);
        assert_close(f.gain_margin.unwrap(), gm, 1e-6, 0.0);
        assert_close(f.m_s, m_s, 1e-6, 0.0);
        assert_close(f.deviation_per_ampere.unwrap(), dev, 1e-6, 0.0);
        assert_close(f.t_recovery.unwrap(), t, 1e-9, 0.0);
    }
}

/// The switched converter of `p` with ideal switches and an extra load current that steps by
/// `i_step` (A) at `t_step` (s), controlled by the law of the module docs.
fn simulate(p: &ControlPlant, g: &ControlGains, i_step: f64, t_step: f64, t: f64) -> ControlTrace {
    let d0 = p.duty().unwrap();
    let pwm = Pwm::new(p.f_sw, d0);
    // Inductor current at the turn-on edge: mean value minus half the ripple.
    let i_l = match p.kind {
        PlantKind::Boost => p.i_out / (1.0 - d0) - 0.5 * p.v_in * d0 / (p.l * p.f_sw),
        _ => p.i_out - 0.5 * p.v_out * (1.0 - d0) / (p.l * p.f_sw),
    };
    let mut c = Circuit::new();
    let (n_in, sw, x, out, cap) = (
        c.add_node("in"),
        c.add_node("sw"),
        c.add_node("x"),
        c.add_node("out"),
        c.add_node("cap"),
    );
    c.voltage_source("Vin", n_in, G, Waveform::Dc { value: p.v_in });
    match p.kind {
        PlantKind::Boost => {
            c.resistor("Rl", n_in, x, p.r_l)
                .inductor("L", x, sw, p.l, i_l)
                .switch("Q", sw, G, 0.0, 1e9, pwm.clone())
                .switch("QR", sw, out, 0.0, 1e9, pwm.complement());
        }
        _ => {
            c.switch("Q", n_in, sw, 0.0, 1e9, pwm.clone())
                .switch("QR", sw, G, 0.0, 1e9, pwm.complement())
                .inductor("L", sw, x, p.l, i_l)
                .resistor("Rl", x, out, p.r_l);
        }
    }
    c.resistor("Resr", out, cap, p.r_esr)
        .capacitor("C", cap, G, p.c, p.v_out)
        .resistor("R", out, G, p.v_out / p.i_out)
        .current_source(
            "Istep",
            out,
            G,
            Waveform::Step {
                v0: 0.0,
                v1: i_step,
                t0: t_step,
            },
        );
    let mut l = ControlLoop::new(p.t_sample);
    l.t_delay = p.t_delay;
    l.inputs = vec![ControlSignal::Voltage { a: out, b: G }];
    l.outputs = vec![DutyOutput {
        gates: vec!["Q".into(), "QR".into()],
        initial: None,
    }];
    let (g, t_s, v_ref) = (*g, p.t_sample, p.v_out);
    let (mut integral, mut slope, mut v_last) = (d0, 0.0, None);
    let mut law = move |s: &ControlSample, d: &mut [f64]| -> Result<()> {
        let v = s.inputs[0];
        integral += g.ki * t_s * (v_ref - v);
        slope += ((v - v_last.unwrap_or(v)) / t_s - slope) * t_s / (g.t_f + t_s);
        v_last = Some(v);
        d[0] = integral + g.kp * (v_ref - v) - g.kd * slope;
        Ok(())
    };
    let opts = SwitchingOptions {
        rel_tol: 1e-7,
        ..SwitchingOptions::new(t, 0.05 / p.f_sw)
    };
    c.switching_transient_controlled(&opts, None, &l, &mut law, &mut go)
        .unwrap()
        .trace
}

/// Largest deviation and recovery time after a small load step in the switched simulation equal
/// the prediction of the linear model. The step (2 % of the load) keeps the duty in the linear
/// range; the nonlinear rest is of the order of the step.
#[test]
fn load_step_of_the_switched_converter_follows_the_prediction() {
    let mut two = buck(20.0);
    (two.t_sample, two.t_delay) = (1e-5, 5e-6);
    // Two PWM periods per sample and a delay that is no whole number of periods: 1.7 act as 2.
    let mut between = boost(5.0);
    (between.t_sample, between.t_delay) = (2e-5, 1.7e-5);
    let mut ideal = boost(5.0);
    ideal.t_delay = 0.0;
    for (p, g) in [
        (buck(20.0), gains(4e-3, 300.0, 6e-7, 2.5e-6)),
        (two, gains(3e-3, 200.0, 5e-7, 2.5e-6)),
        (boost(5.0), gains(6e-3, 50.0, 2e-6, 5e-6)),
        (ideal, gains(6e-3, 50.0, 2e-6, 5e-6)),
        (between, gains(3e-3, 25.0, 1e-6, 5e-6)),
    ] {
        let expected = p.analyse(&g, p.i_out).unwrap();
        // Long enough for the start of the run to die away.
        let n = |t: f64| (t / p.t_sample).ceil() * p.t_sample;
        let settle = n(12.0 * expected.t_recovery.unwrap());
        let i_step = 0.02 * p.i_out;
        // 1 ns after a sample, so that rounding does not decide on which side of it the step is.
        let trace = simulate(&p, &g, i_step, settle + 1e-9, 1.4 * settle);
        let k0 = trace.times.iter().position(|t| *t > settle - 1e-9).unwrap();
        let v0 = trace.inputs[0][k0];
        let peak = expected.deviation_per_ampere.unwrap() * i_step;
        let f = step_response(
            &trace.times,
            &trace.inputs[0],
            &StepWindow {
                t_step: trace.times[k0],
                t_end: None,
                reference: v0,
                band: 0.1 * peak,
            },
        )
        .unwrap();
        assert_close(f.undershoot, peak, 3e-3, 0.0);
        // The prediction is the first sample inside the band, the figure the crossing before it.
        let t = f.t_settling.unwrap();
        let t_expected = expected.t_recovery.unwrap();
        assert!(
            t <= t_expected + 1.5 * p.t_sample && t >= t_expected - 2.5 * p.t_sample,
            "{:?}: {t} s, predicted {t_expected} s",
            p.kind
        );
        assert!(f.final_error.abs() < 0.02 * peak);
    }
}

/// The gain margin is the real stability limit of the switched converter: 7 % below it a
/// disturbance dies away, 7 % above it grows.
#[test]
fn switched_converter_oscillates_above_the_gain_margin() {
    for (p, g) in [
        (buck(20.0), gains(4e-3, 300.0, 6e-7, 2.5e-6)),
        (buck(10.0), gains(1e-3, 40.0, 0.0, 0.0)),
        (boost(5.0), gains(6e-3, 50.0, 2e-6, 5e-6)),
    ] {
        let limit = p.analyse(&g, p.i_out).unwrap().gain_margin.unwrap();
        for (k, grows) in [(0.93 * limit, false), (1.07 * limit, true)] {
            let g = gains(k * g.kp, k * g.ki, k * g.kd, g.t_f);
            assert_eq!(p.analyse(&g, p.i_out).unwrap().stable, !grows);
            let n = if g.kd > 0.0 { 160 } else { 800 };
            let trace = simulate(&p, &g, 1e-3 * p.i_out, 1e-9, n as f64 * p.t_sample);
            let v = &trace.inputs[0];
            // Peak-to-peak value of the second and of the last quarter.
            let span = |r: std::ops::Range<usize>| {
                let part = &v[r];
                part.iter().copied().fold(f64::MIN, f64::max)
                    - part.iter().copied().fold(f64::MAX, f64::min)
            };
            let ratio = span(3 * n / 4..n) / span(n / 4..n / 2);
            assert!(
                if grows { ratio > 1.3 } else { ratio < 0.77 },
                "{:?} at {k}: ratio {ratio}",
                p.kind
            );
        }
    }
}

#[test]
fn buck_designs_keep_their_targets() {
    designs_keep_their_targets(PlantKind::Buck);
}

#[test]
fn boost_designs_keep_their_targets() {
    designs_keep_their_targets(PlantKind::Boost);
}

/// A design keeps every target in both operating points, over a wide range of converters.
fn designs_keep_their_targets(kind: PlantKind) {
    let mut n = 0;
    for f_sw in [50e3, 500e3] {
        for ripple in [0.15, 0.5] {
            for (dv, esr) in [(0.002, 0.0), (0.01, 0.3)] {
                let (v_in, v_out, i_out) = match kind {
                    PlantKind::Buck => (48.0, 12.0, 10.0),
                    _ => (24.0, 60.0, 4.0),
                };
                // L and C from the usual ripple formulas (CCM, ideal components).
                let (l, c) = match kind {
                    PlantKind::Buck => {
                        let di = ripple * i_out;
                        (
                            v_out * (1.0 - v_out / v_in) / (di * f_sw),
                            di / (8.0 * f_sw * dv * v_out),
                        )
                    }
                    _ => {
                        let d = 1.0 - v_in / v_out;
                        let di = ripple * i_out / (1.0 - d);
                        (v_in * d / (di * f_sw), i_out * d / (f_sw * dv * v_out))
                    }
                };
                let mut p = ControlPlant::new(kind, v_in, v_out, i_out, l, c, f_sw);
                p.r_l = 0.005 * v_in / i_out;
                p.r_esr = esr * (l / c).sqrt();
                let mut t = DesignTarget::new(&p);
                t.i_out_min = 0.2 * i_out;
                t.phase_margin_deg = 50.0;
                for law in [ControlLaw::Pi, ControlLaw::Pid] {
                    let d = p.design(law, &t).unwrap();
                    for f in [&d.full_load, &d.min_load] {
                        assert!(f.stable, "{p:?} {d:?}");
                        assert!(f.phase_margin_deg.unwrap() >= 50.0);
                        assert!(f.gain_margin.is_none_or(|g| g >= 2.0));
                        assert!(f.m_s <= 2.0, "{p:?} {law:?} {f:?}");
                        assert!(f.f_crossover.unwrap() <= t.f_c_max);
                    }
                    assert_eq!(d.full_load, p.analyse(&d.gains, i_out).unwrap());
                    assert_eq!(d.gains.kd > 0.0, law == ControlLaw::Pid);
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 16);
}

/// The derivative part damps the output filter: the PID design recovers from a load step with a
/// smaller deviation and faster than the PI design, and a smaller allowed crossover costs speed.
#[test]
fn pid_beats_pi_and_a_slower_loop_deviates_more() {
    let p = buck(20.0);
    let t = DesignTarget::new(&p);
    let pi = p.design(ControlLaw::Pi, &t).unwrap().full_load;
    let design = p.design(ControlLaw::Pid, &t).unwrap();
    // The search is deterministic.
    assert_eq!(design, p.design(ControlLaw::Pid, &t).unwrap());
    let pid = design.full_load;
    assert!(pid.deviation_per_ampere.unwrap() < 0.8 * pi.deviation_per_ampere.unwrap());
    assert!(pid.t_recovery.unwrap() < 0.5 * pi.t_recovery.unwrap());
    let mut slow = t.clone();
    slow.f_c_max = 0.4 * pid.f_crossover.unwrap();
    let slow = p.design(ControlLaw::Pid, &slow).unwrap();
    assert!(slow.full_load.deviation_per_ampere.unwrap() > pid.deviation_per_ampere.unwrap());
}

/// The figures of the design for `p` keep `t` at both loads.
fn figures_keep(p: &ControlPlant, t: &DesignTarget, law: ControlLaw) {
    let d = p.design(law, t).unwrap();
    for f in [&d.full_load, &d.min_load] {
        assert!(f.stable, "{f:?}");
        assert!(f.phase_margin_deg.unwrap() >= t.phase_margin_deg, "{f:?}");
        assert!(f.gain_margin.is_none_or(|g| g >= t.gain_margin), "{f:?}");
        assert!(f.m_s <= t.m_s_max, "{f:?}");
        assert!(f.f_crossover.unwrap() <= t.f_c_max, "{f:?}");
    }
}

/// Two boost converters with a sharp resonance peak just at the loop gain 1 (found by a review
/// with random converters): the peak lies between the points of a frequency grid. The figures of
/// given gains see it, and a design keeps its targets.
#[test]
fn a_resonance_peak_between_the_grid_points_counts() {
    let mut p = ControlPlant::new(
        PlantKind::Boost,
        366.4085630623882,
        772.1457983886579,
        60.911077802242296,
        0.00031187720377341796,
        0.024031172759498443,
        14922.837549497686,
    );
    p.r_esr = 0.008985144139773684;
    p.t_sample = 2.0 / p.f_sw;
    p.t_delay = 0.0002479421214448954;
    // |L| > 1 from 27.4747 Hz to 27.5481 Hz with 67.9° (checked point by point on a dense grid).
    let f = p
        .analyse(&gains(5.44e-5, 0.00423, 0.0, 0.0), p.i_out)
        .unwrap();
    assert!(f.stable);
    assert_close(f.f_crossover.unwrap(), 27.5481, 1e-4, 0.0);
    assert_close(f.phase_margin_deg.unwrap(), 67.9, 2e-3, 0.0);
    let mut t = DesignTarget::new(&p);
    (t.phase_margin_deg, t.gain_margin, t.m_s_max) = (75.0, 1.5, 3.0);
    figures_keep(&p, &t, ControlLaw::Pi);

    let mut p = ControlPlant::new(
        PlantKind::Boost,
        381.9311213044519,
        803.9305067999244,
        1.2072643531307918,
        0.12165488697525799,
        1.764192097921003e-5,
        9082.404100350515,
    );
    (p.r_l, p.r_esr) = (0.4679264925358749, 0.0931565127083137);
    p.t_sample = 4.0 / p.f_sw;
    p.t_delay = 0.00011010300675362014;
    let mut t = DesignTarget::new(&p);
    (t.phase_margin_deg, t.f_c_max) = (45.0, 2.270601025087629);
    figures_keep(&p, &t, ControlLaw::Pid);
}

/// The design is for a small switching ripple. Far below the resonance of the output filter the
/// output voltage is not `v_out` at all.
#[test]
fn a_large_ripple_is_an_error() {
    let p = ControlPlant::new(PlantKind::Buck, 48.0, 12.0, 20.0, 1e-7, 1e-4, 100.0);
    let e = p
        .design(ControlLaw::Pid, &DesignTarget::new(&p))
        .unwrap_err();
    assert!(e.to_string().contains("ripple"), "{e}");
    assert!(p.analyse(&gains(1e-3, 1.0, 0.0, 0.0), 20.0).is_err());
}

/// Closed forms: duty cycle with the drop at r_l and the CCM boundary of ideal converters
/// (R. W. Erickson and D. Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 3 and 5).
#[test]
fn duty_and_ccm_boundary_closed_forms() {
    // Buck: (12 + 0.005·20)/48; ΔI/2 = 12·0.75/(2·4.7e-6·200e3).
    assert_close(buck(20.0).duty().unwrap(), 12.1 / 48.0, 1e-14, 0.0);
    assert_close(buck(20.0).i_out_ccm().unwrap(), 9.0 / 1.88, 1e-12, 0.0);
    // Boost: d' = 0.4 solves d'²·60 − d'·V_in + r_l·I_o = 0 for r_l·I_o = 0.4·24.5 − 9.6 = 0.2.
    let mut p = ControlPlant::new(PlantKind::Boost, 24.5, 60.0, 4.0, 1e-4, 1e-4, 1e5);
    p.r_l = 0.05;
    assert_close(p.duty().unwrap(), 0.6, 1e-12, 0.0);
    // 24 → 48 V: D = 0.5, ΔI/2·(1 − D) = 24·0.5/(2·22e-6·100e3)·0.5.
    assert_close(boost(5.0).i_out_ccm().unwrap(), 6.0 / 4.4, 1e-12, 0.0);
}

#[test]
fn out_of_range_values_are_errors() {
    let law = ControlLaw::Pid;
    let t = DesignTarget::new(&buck(20.0));
    let bad_plant = |f: &dyn Fn(&mut ControlPlant)| {
        let mut p = buck(20.0);
        f(&mut p);
        assert!(p.design(law, &t).is_err(), "{p:?}");
        assert!(p.duty().is_err() && p.i_out_ccm().is_err());
        assert!(p.analyse(&gains(1e-3, 1.0, 0.0, 0.0), 1.0).is_err());
    };
    for x in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        bad_plant(&|p| p.v_in = x);
        bad_plant(&|p| p.v_out = x);
        bad_plant(&|p| p.i_out = x);
        bad_plant(&|p| p.l = x);
        bad_plant(&|p| p.c = x);
        bad_plant(&|p| p.f_sw = x);
        bad_plant(&|p| p.t_sample = x);
    }
    for x in [-1.0, f64::NAN, f64::INFINITY] {
        bad_plant(&|p| p.r_l = x);
        bad_plant(&|p| p.r_esr = x);
        bad_plant(&|p| p.t_delay = x);
    }
    bad_plant(&|p| p.v_out = 50.0);
    bad_plant(&|p| p.kind = PlantKind::Boost);
    bad_plant(&|p| p.r_l = 10.0);
    bad_plant(&|p| p.t_sample = 7e-6);
    bad_plant(&|p| p.t_sample = 2.5e-6);
    bad_plant(&|p| p.t_sample = 101.0 * 5e-6);
    bad_plant(&|p| p.t_delay = 51e-6);

    let bad_target = |f: &dyn Fn(&mut DesignTarget)| {
        let mut t = t.clone();
        f(&mut t);
        assert!(buck(20.0).design(law, &t).is_err(), "{t:?}");
    };
    for x in [0.0, 90.0, f64::NAN] {
        bad_target(&|t| t.phase_margin_deg = x);
    }
    for x in [1.0, f64::NAN, f64::INFINITY] {
        bad_target(&|t| t.gain_margin = x);
        bad_target(&|t| t.m_s_max = x);
    }
    for x in [0.0, f64::NAN, f64::INFINITY] {
        bad_target(&|t| t.f_c_max = x);
    }
    for x in [-1.0, 21.0, f64::NAN] {
        bad_target(&|t| t.i_out_min = x);
    }
    for x in [-1e-6, f64::NAN, f64::INFINITY] {
        bad_target(&|t| t.t_f = x);
    }
    for g in [
        gains(1e-3, 0.0, 0.0, 0.0),
        gains(-1e-3, 1.0, 0.0, 0.0),
        gains(1e-3, f64::NAN, 0.0, 0.0),
        gains(1e-3, 1.0, f64::INFINITY, 0.0),
    ] {
        assert!(buck(20.0).analyse(&g, 20.0).is_err());
    }
}

/// A lossless output filter without load has no damping at all: no PI controller is stable
/// there, and the message says what helps.
#[test]
fn an_impossible_target_says_what_to_change() {
    let mut p = buck(20.0);
    (p.r_l, p.r_esr) = (0.0, 0.0);
    let mut t = DesignTarget::new(&p);
    t.i_out_min = 0.0;
    let e = p.design(ControlLaw::Pi, &t).unwrap_err().to_string();
    assert!(e.contains("PID"), "{e}");
    let d = p.design(ControlLaw::Pid, &t).unwrap();
    assert!(d.min_load.stable && d.min_load.i_out == 0.0);
}
