//! Verification of the multi-winding transformer element (V23-CORE-01, issue #232) against
//! closed forms written out in each test (never values from running the code).
//!
//! Model under test (module `circuit::transformer`): v_k = R_k·i_k + L_σk·di_k/dt +
//! n_k·L_m·di_m/dt, i_m = Σ n_j·i_j, n_k = N_k/N_1, currents into the dotted terminal `a`.

mod common;

use std::f64::consts::{PI, TAU};

use common::assert_close;
use jouleon_core::circuit::losses::circuit_losses;
use jouleon_core::circuit::{
    periodic_steady_state, transformer_losses, Circuit, ElementKind, InitialCondition,
    IntegrationMethod, NodeId, PeriodicMode, PeriodicOptions, Pwm, SwitchingOptions,
    TransformerCore, TransformerWinding, TransientOptions, Waveform,
};
use jouleon_core::losses::SteinmetzParams;
use jouleon_core::Error;

const G: NodeId = NodeId::GROUND;

/// Minimal complex arithmetic for the phasor closed forms.
#[derive(Debug, Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    /// Im(X·e^{jωt}): the time value of a phasor X of a sine source V̂·sin(ωt) = Im(V̂·e^{jωt}).
    fn at(self, wt: f64) -> f64 {
        self.0 * wt.sin() + self.1 * wt.cos()
    }
}

fn par(a: C, b: C) -> C {
    a.mul(b).div(a.add(b))
}

fn winding(a: NodeId, b: NodeId, turns: f64, r: f64, l_leak: f64) -> TransformerWinding {
    TransformerWinding::new(a, b, turns, r, l_leak)
}

/// Ideal ratio: with L_m → ∞ (10 H against a 10 Ω load at 50 kHz) and tiny leakage, the
/// secondary voltage is v_2 = (N_2/N_1)·v_1 (Erickson & Maksimović, 3rd ed., ideal
/// transformer). Leakage error bound: ω·(L_σ2 + n²·L_σ1)·Î_2 = 3.1e5·1.25e-9·0.5 A = 2e-4 V
/// against n·V̂ = 5 V, i.e. 4e-5 relative; the trapezoidal phase error at 400 steps per period
/// is (ωh)²/12 = 2e-5; tolerance 2e-4·n·V̂. The secondary is not grounded (isolated), so this
/// also exercises the reference of an isolated winding circuit: its node voltages are taken
/// relative to its own terminal b.
#[test]
fn ideal_ratio_with_resistive_load() {
    let (v_hat, f, n1, n2, r_load) = (10.0, 50e3, 10.0, 5.0, 10.0);
    let n = n2 / n1;
    let mut c = Circuit::new();
    let (p, s_a, s_b) = (c.add_node("p"), c.add_node("sa"), c.add_node("sb"));
    c.voltage_source(
        "V1",
        p,
        G,
        Waveform::Sine {
            offset: 0.0,
            amplitude: v_hat,
            f,
            phase: 0.0,
        },
    )
    .transformer(
        "T1",
        10.0,
        &[
            winding(p, G, n1, 0.0, 1e-9),
            winding(s_a, s_b, n2, 0.0, 1e-9),
        ],
        None,
    )
    .resistor("RL", s_a, s_b, r_load);
    let t = 1.0 / f;
    let opts = TransientOptions {
        t_stop: 3.0 * t,
        h: t / 400.0,
        method: IntegrationMethod::Trapezoidal,
        initial: InitialCondition::Elements,
    };
    let res = c.transient(&opts).unwrap();
    let (v1, va, vb) = (res.voltage(p), res.voltage(s_a), res.voltage(s_b));
    for k in 1..res.times.len() {
        assert_close(va[k] - vb[k], n * v1[k], 0.0, 2e-4 * n * v_hat);
    }
    // Secondary current into the dot: i_2 = −v_2/R_L; primary i_1 ≈ −n·i_2 (ampere-turns).
    let i2 = res.current("T1.2").unwrap();
    let i1 = res.current("T1").unwrap();
    let k = res.times.len() - 1;
    assert_close(i2[k], -(va[k] - vb[k]) / r_load, 1e-9, 1e-12);
    // Magnetizing current ≤ V̂/(ω·L_m) = 3.2e-6 A plus its start offset of the same size.
    assert_close(i1[k], -n * i2[k], 0.0, 1e-5);

    // The same through the adaptive switching engine (no switches).
    let sw = SwitchingOptions {
        rel_tol: 1e-6,
        ..SwitchingOptions::new(3.0 * t, t / 100.0)
    };
    let r = c.switching_transient(&sw, None).unwrap();
    let (v1, va, vb) = (r.voltage(p), r.voltage(s_a), r.voltage(s_b));
    for k in 1..r.times.len() {
        assert_close(va[k] - vb[k], n * v1[k], 0.0, 2e-4 * n * v_hat);
    }
}

/// Magnetizing current ramp with open secondary: a DC step V on winding 1 (R_1 = 0) gives
/// di_1/dt = V/(L_m + L_σ1), i.e. i_1(t) = V·t/(L_m + L_σ1), and the open winding 2 shows the
/// induced voltage v_2 = n·L_m·di_m/dt = n·V·L_m/(L_m + L_σ1). Both integration rules are exact
/// for a linear ramp (backward Euler and trapezoidal integrate a constant derivative
/// exactly). The secondary is "open" through R_big = 1e15 Ω (a node reached only through a
/// winding has no defined voltage at t = 0, as for an inductor): its current
/// v_2/R_big = 3.6e-14 A shifts i_1 = i_m − n·i_2 by 1.1e-13 A; tolerance 1e-9 relative plus
/// 1e-12 A.
#[test]
fn magnetizing_current_ramp_with_open_secondary() {
    let (v, l_m, l_s1, l_s2, n1, n2) = (12.0, 2e-3, 10e-6, 3e-6, 8.0, 24.0);
    let n = n2 / n1;
    let mut c = Circuit::new();
    let (p, s_a, s_b) = (c.add_node("p"), c.add_node("sa"), c.add_node("sb"));
    c.voltage_source("V1", p, G, Waveform::Dc { value: v })
        .transformer(
            "T1",
            l_m,
            &[
                winding(p, G, n1, 0.0, l_s1),
                winding(s_a, s_b, n2, 0.0, l_s2),
            ],
            None,
        )
        .resistor("Rbig", s_a, s_b, 1e15);
    let opts = TransientOptions {
        t_stop: 1e-4,
        h: 1e-6,
        method: IntegrationMethod::Trapezoidal,
        initial: InitialCondition::Elements,
    };
    let res = c.transient(&opts).unwrap();
    let i1 = res.current("T1").unwrap();
    let i2 = res.current("T1.2").unwrap();
    let (va, vb) = (res.voltage(s_a), res.voltage(s_b));
    for (k, &t) in res.times.iter().enumerate() {
        assert_close(i1[k], v * t / (l_m + l_s1), 1e-9, 1e-12);
        assert_close(i2[k], 0.0, 0.0, 1e-12);
        if k > 0 {
            assert_close(va[k] - vb[k], n * v * l_m / (l_m + l_s1), 1e-9, 0.0);
        }
    }
    // Adaptive engine: the same ramp.
    let r = c
        .switching_transient(&SwitchingOptions::new(1e-4, 1e-5), None)
        .unwrap();
    let i1 = r.current(&c, "T1").unwrap();
    for (k, &t) in r.times.iter().enumerate() {
        assert_close(i1[k], v * t / (l_m + l_s1), 1e-9, 1e-12);
    }
}

/// Sinusoidal steady state of the full T model with a resistive load, phasor closed form
/// (Erickson & Maksimović, equivalent circuit referred to winding 1):
/// Z_1 = R_1 + jωL_σ1, Z_m = jωL_m, Z_2 = R_2 + R_L + jωL_σ2,
/// E = V_1·(Z_m ∥ Z_2/n²)/(Z_1 + Z_m ∥ Z_2/n²), I_2 = −n·E/Z_2, V_load = −R_L·I_2,
/// I_1 = V_1/(Z_1 + Z_m ∥ Z_2/n²).
///
/// The run starts at the closed-form currents at t = 0 (Im of the phasors for a sine source),
/// so it is in steady state from the start; the trapezoidal phase and amplitude error at 1000
/// steps per period is (ωh)²/12 = 3.3e-6 relative per period, accumulated over 3 periods
/// 1e-5; tolerance 1e-4 of the amplitude. Periodic shooting from a zero state must find the
/// same winding currents at t = 0 (the transformer currents are its states); tolerance 1e-4
/// (trapezoidal at h = T/1000, 3.3e-6). Energy: the period average of the source power equals
/// ½|I_1|²R_1 + ½|I_2|²(R_2 + R_L) (closed form) and the copper loss per winding ½|I_k|²R_k.
#[test]
fn leakage_load_divider_in_sinusoidal_steady_state() {
    let (v_hat, f) = (100.0, 10e3);
    let (n1, n2, l_m, l_s1, l_s2, r1, r2, r_l) = (20.0, 10.0, 2e-3, 20e-6, 5e-6, 0.5, 0.2, 5.0);
    let n = n2 / n1;
    let w = TAU * f;
    let z1 = C(r1, w * l_s1);
    let zm = C(0.0, w * l_m);
    let z2 = C(r2 + r_l, w * l_s2);
    let zp = par(zm, z2.scale(1.0 / (n * n)));
    let v1 = C(v_hat, 0.0);
    let i1 = v1.div(z1.add(zp));
    let e = i1.mul(zp);
    let i2 = e.scale(-n).div(z2);
    let v_load = i2.scale(-r_l);

    let build = |i10: f64, i20: f64| {
        let mut c = Circuit::new();
        let (p, sa) = (c.add_node("p"), c.add_node("sa"));
        let mut w1 = winding(p, G, n1, r1, l_s1);
        let mut w2 = winding(sa, G, n2, r2, l_s2);
        w1.i0 = i10;
        w2.i0 = i20;
        c.voltage_source(
            "V1",
            p,
            G,
            Waveform::Sine {
                offset: 0.0,
                amplitude: v_hat,
                f,
                phase: 0.0,
            },
        )
        .transformer("T1", l_m, &[w1, w2], None)
        .resistor("RL", sa, G, r_l);
        (c, sa)
    };
    let (c, sa) = build(i1.at(0.0), i2.at(0.0));
    let t = 1.0 / f;
    let opts = TransientOptions {
        t_stop: 3.0 * t,
        h: t / 1000.0,
        method: IntegrationMethod::Trapezoidal,
        initial: InitialCondition::Elements,
    };
    let res = c.transient(&opts).unwrap();
    let vs = res.voltage(sa);
    let ip = res.current("T1").unwrap();
    let is = res.current("T1.2").unwrap();
    for (k, &tk) in res.times.iter().enumerate().skip(1) {
        assert_close(vs[k], v_load.at(w * tk), 0.0, 1e-4 * v_load.abs());
        assert_close(ip[k], i1.at(w * tk), 0.0, 1e-4 * i1.abs());
        assert_close(is[k], i2.at(w * tk), 0.0, 1e-4 * i2.abs());
    }

    // Periodic steady state by shooting from zero currents.
    let (c0, _) = build(0.0, 0.0);
    // h_max = T/1000 is below the steps the LTE control would take at rel_tol = 1e-4, so
    // every period has the same step sequence (a circuit without switching events has no
    // event that resets it) and the residual can reach ss_tol.
    let popts = PeriodicOptions::new(PeriodicMode::Shooting, t / 1000.0);
    let pss = periodic_steady_state(&c0, t, None, &popts).unwrap();
    let st = &pss.waveforms.state_elements;
    let x_of = |name: &str| {
        let j = c0.elements.iter().position(|e| e.name == name).unwrap();
        pss.x0[st.iter().position(|&s| s == j).unwrap()]
    };
    assert_close(x_of("T1"), i1.at(0.0), 0.0, 1e-4 * i1.abs());
    assert_close(x_of("T1.2"), i2.at(0.0), 0.0, 1e-4 * i2.abs());

    // Energy balance over the steady-state period.
    let p_in = 0.5 * (v1.0 * i1.0 + v1.1 * i1.1);
    let p_cu1 = 0.5 * i1.abs().powi(2) * r1;
    let p_cu2 = 0.5 * i2.abs().powi(2) * r2;
    let p_load = 0.5 * i2.abs().powi(2) * r_l;
    assert_close(p_in, p_cu1 + p_cu2 + p_load, 1e-12, 0.0); // closed-form consistency
    let wf = &pss.waveforms;
    let bal = circuit_losses(&c0, wf, (0.0, t), &[], &[]).unwrap().power;
    assert_close(bal.p_sources, p_in, 1e-4, 0.0);
    assert_close(bal.p_dissipated, p_cu1 + p_cu2 + p_load, 1e-4, 0.0);
    assert_close(bal.residual, 0.0, 0.0, 1e-4 * p_in);
    let tl = transformer_losses(&c0, wf, (0.0, t)).unwrap();
    assert_eq!(tl.len(), 1);
    assert_close(tl[0].windings[0].p_copper, p_cu1, 1e-4, 0.0);
    assert_close(tl[0].windings[1].p_copper, p_cu2, 1e-4, 0.0);
    assert_close(tl[0].windings[1].i_rms, i2.abs() / 2f64.sqrt(), 1e-4, 0.0);
    assert_close(tl[0].p_copper, p_cu1 + p_cu2, 1e-4, 0.0);
    assert!(tl[0].p_core.is_none() && tl[0].b_peak.is_none());
    // Magnetizing current referred to winding 1: I_m = E/Z_m.
    let i_m = e.div(zm);
    assert_close(tl[0].i_m_rms, i_m.abs() / 2f64.sqrt(), 1e-3, 0.0);
}

/// Energy conservation of a lossless LC-transformer network (no resistors, isolated
/// secondary): E = ½C_1v_1² + ½C_2v_2² + ½·iᵀ·L·i is constant. The trapezoidal rule
/// conserves this quadratic invariant exactly for a linear lossless network (each step is a
/// Cayley transform; with Tellegen's theorem for the step-averaged voltages and currents,
/// ΔE = (h/4)·Σ v̄·ī = 0), so with the fixed-step trapezoidal analysis the tolerance is
/// round-off: 1e-9 of E(0). E(0) = ½·L_11·i_0² with L_11 = L_m + L_σ1 (closed form).
/// The adaptive engine takes the error-controlled steps of a circuit without switches with
/// SDIRK4 since #262 (L-stable, not conservative: it damps the energy by its local error, a
/// drift that grows with the run length), so there the invariant holds to the tolerance:
/// measured 1.2e-6 = 0.012·rel_tol of E(0) over this 2 ms run (1484 of 1502 steps SDIRK4),
/// bound 0.05·rel_tol.
#[test]
fn lossless_network_conserves_energy() {
    let (l_m, l_s1, l_s2, n1, n2, c1, c2, i0) = (1e-3, 2e-5, 4e-5, 5.0, 10.0, 1e-6, 2e-6, 2.0);
    let mut c = Circuit::new();
    let (p, sa, sb) = (c.add_node("p"), c.add_node("sa"), c.add_node("sb"));
    let mut w1 = winding(p, G, n1, 0.0, l_s1);
    w1.i0 = i0;
    c.transformer("T1", l_m, &[w1, winding(sa, sb, n2, 0.0, l_s2)], None)
        .capacitor("C1", p, G, c1, 0.0)
        .capacitor("C2", sa, sb, c2, 0.0);
    let e0 = 0.5 * (l_m + l_s1) * i0 * i0;
    let n = n2 / n1;
    let energy = |vp: f64, v2: f64, ip: f64, is: f64| {
        let i_m = ip + n * is;
        0.5 * c1 * vp.powi(2)
            + 0.5 * c2 * v2.powi(2)
            + 0.5 * (l_s1 * ip.powi(2) + l_s2 * is.powi(2) + l_m * i_m.powi(2))
    };

    // Fixed-step trapezoidal rule: conserved to round-off from the end of the first step on
    // (the fixed-step analysis starts with one backward-Euler step, which multiplies the
    // energy of each lossless mode of angular frequency ω by 1/(1 + (ωh)²) once; 0.35 % here,
    // bounded by 1 %).
    let fixed = c
        .transient(&TransientOptions {
            t_stop: 2e-3,
            h: 2e-6,
            method: IntegrationMethod::Trapezoidal,
            initial: InitialCondition::Elements,
        })
        .unwrap();
    let (ip, is) = (fixed.current("T1").unwrap(), fixed.current("T1.2").unwrap());
    let (vp, va, vb) = (fixed.voltage(p), fixed.voltage(sa), fixed.voltage(sb));
    let e1 = energy(vp[1], va[1] - vb[1], ip[1], is[1]);
    assert!(
        e1 <= e0 && e1 > 0.99 * e0,
        "E after the first step {e1}, E(0) {e0}"
    );
    for k in 1..fixed.times.len() {
        assert_close(energy(vp[k], va[k] - vb[k], ip[k], is[k]), e1, 1e-9, 0.0);
    }

    // Adaptive engine: conserved to the tolerance.
    let opts = SwitchingOptions::new(2e-3, 2e-6);
    let res = c.switching_transient(&opts, None).unwrap();
    assert!(res.steps_sdirk > 0);
    let ip = res.current(&c, "T1").unwrap();
    let is = res.current(&c, "T1.2").unwrap();
    let (vp, va, vb) = (res.voltage(p), res.voltage(sa), res.voltage(sb));
    for k in 0..res.times.len() {
        let e = energy(vp[k], va[k] - vb[k], ip[k], is[k]);
        assert_close(e, e0, 0.05 * opts.rel_tol, 0.0);
    }
    // Energy is exchanged: the secondary capacitor is charged at some point.
    let v2_max = va
        .iter()
        .zip(&vb)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(v2_max > 1.0, "{v2_max}");
}

/// Centre-tapped full-wave rectifier (3 windings: winding 2 from its dot to the centre tap,
/// winding 3 from the centre tap, its dot, to the other end): v_out = n·|v_1| with
/// n = N_2/N_1 = N_3/N_1 for ideal diodes, small leakage and large L_m; mean
/// V_out = 2·n·V̂/π, and the blocking diode sees the peak inverse voltage 2·n·V̂ (both
/// closed forms of the centre-tapped rectifier, Mohan, Undeland & Robbins, *Power
/// Electronics*, 3rd ed., ch. 5). Errors: leakage drop ω·(L_σ2 + n²·L_σ1)·Î = 6.3e3·1e-7 H·1 A
/// = 6.3e-4 V (6.3e-5 of the 10 V peak), magnetizing current V̂/(ωL_m) = 0.016 A on the
/// primary only (its drop on L_σ1 is 1e-8 V); diode off-state leakage 20 V/1e6 Ω = 2e-5 A
/// (2e-4 V on the 10 Ω load); the commutation at the zero crossings happens at near-zero
/// current. Tolerances 1e-3 of the peak. (r_off = 1e6 Ω: with 1e9 Ω and 0.1 µH in series the
/// adaptive engine needs steps below h_min at the commutation, with or without a
/// transformer: an off-diode time constant L/r_off of 1e-16 s.)
#[test]
fn centre_tapped_rectifier_three_windings() {
    let (v_hat, f, n1, n2, r_l) = (100.0, 1e3, 10.0, 1.0, 10.0);
    let n = n2 / n1;
    let mut c = Circuit::new();
    let (p, a2, b3, out) = (
        c.add_node("p"),
        c.add_node("a2"),
        c.add_node("b3"),
        c.add_node("out"),
    );
    c.voltage_source(
        "V1",
        p,
        G,
        Waveform::Sine {
            offset: 0.0,
            amplitude: v_hat,
            f,
            phase: 0.0,
        },
    )
    .transformer(
        "T1",
        1.0,
        &[
            winding(p, G, n1, 0.0, 1e-7),
            winding(a2, G, n2, 0.0, 1e-7),
            winding(G, b3, n2, 0.0, 1e-7),
        ],
        None,
    )
    .diode("D2", a2, out, 0.0, 1e6, 0.0)
    .diode("D3", b3, out, 0.0, 1e6, 0.0)
    .resistor("RL", out, G, r_l);
    assert_eq!(c.elements.len(), 7);
    assert!(matches!(c.elements[3].kind, ElementKind::Winding { .. }));
    let t = 1.0 / f;
    let opts = SwitchingOptions {
        rel_tol: 1e-6,
        abs_tol: 1e-9,
        record_from: 2.0 * t,
        ..SwitchingOptions::new(3.0 * t, t / 200.0)
    };
    let res = c.switching_transient(&opts, None).unwrap();
    let (vo, vp, va2, vb3) = (
        res.voltage(out),
        res.voltage(p),
        res.voltage(a2),
        res.voltage(b3),
    );
    for k in 0..res.times.len() {
        assert_close(vo[k], n * vp[k].abs(), 0.0, 1e-3 * n * v_hat);
        // Dot convention: both halves carry +n·v_1 from dot to undotted end.
        assert_close(va2[k], n * vp[k], 0.0, 1e-3 * n * v_hat);
        assert_close(vb3[k], -n * vp[k], 0.0, 1e-3 * n * v_hat);
    }
    let mean = res.integrate(&vo, None, 2.0 * t, 3.0 * t) / t;
    assert_close(mean, 2.0 * n * v_hat / PI, 1e-3, 0.0);
    let d3 = res.element_voltage(&c, 5);
    let piv = d3.iter().copied().fold(0.0, f64::min);
    assert_close(-piv, 2.0 * n * v_hat, 1e-3, 0.0);
    // Ampere-turn balance: N_1·i_1 + N_2·i_2 + N_3·i_3 = N_1·i_m with |i_m| ≤ V̂/(ωL_m)
    // plus its start offset (same size).
    let (i1, i2, i3) = (
        res.current(&c, "T1").unwrap(),
        res.current(&c, "T1.2").unwrap(),
        res.current(&c, "T1.3").unwrap(),
    );
    let i_m_max = 2.0 * v_hat / (TAU * f * 1.0);
    for k in 0..res.times.len() {
        assert!((i1[k] + n * i2[k] + n * i3[k]).abs() <= 1.01 * i_m_max);
    }
}

/// Core loss of the magnetizing flux: a ±V square wave (ideal half bridge of two sources)
/// on winding 1, open secondary, R_1 = 0: the flux is a triangle with
/// ΔB = L_m·ΔI_m/(N_1·A_e), ΔI_m = V·(T/2)/(L_m + L_σ1), duty 1/2. iGSE closed form
/// (Venkatachalam 2002, eq. (13), α = 2): P_v = k_i·ΔB^β·f²·(1/D + 1/(1 − D)) = 4·k_i·ΔB^β·f²
/// with k_i = k/((2π)^(α−1)·2^(β−α)·∫₀^{2π}cos²θ dθ) = k/(2π·2^(β−2)·π). The ramp is exact
/// (see the ramp test; the secondary is open through 1e12 Ω, ≤ 1e-11 A), so the tolerance is
/// 1e-9.
#[test]
fn core_loss_of_triangular_magnetizing_flux() {
    let (v, f, l_m, l_s1, n1, a_e, v_e) = (24.0, 100e3, 400e-6, 4e-6, 6.0, 50e-6, 5e-6);
    let st = SteinmetzParams {
        k: 3.0,
        alpha: 2.0,
        beta: 2.5,
    };
    let mut c = Circuit::new();
    let (pp, pm, x, sa, sb) = (
        c.add_node("pp"),
        c.add_node("pm"),
        c.add_node("x"),
        c.add_node("sa"),
        c.add_node("sb"),
    );
    let pwm = Pwm::new(f, 0.5);
    c.voltage_source("Vp", pp, G, Waveform::Dc { value: v })
        .voltage_source("Vm", pm, G, Waveform::Dc { value: -v })
        .switch("S1", pp, x, 0.0, 1e9, pwm.clone())
        .switch("S2", pm, x, 0.0, 1e9, pwm.complement())
        .transformer(
            "T1",
            l_m,
            &[
                winding(x, G, n1, 0.0, l_s1),
                winding(sa, sb, 2.0, 0.1, 1e-6),
            ],
            Some(TransformerCore {
                steinmetz: st,
                a_e,
                v_e,
            }),
        )
        .resistor("Rbig", sa, sb, 1e12);
    let t = 1.0 / f;
    let res = c
        .switching_transient(&SwitchingOptions::new(t, t / 50.0), None)
        .unwrap();
    let tl = transformer_losses(&c, &res, (0.0, t)).unwrap();
    let d_i = v * 0.5 * t / (l_m + l_s1);
    let d_b = l_m * d_i / (n1 * a_e);
    let k_i = st.k / (TAU * 2f64.powf(st.beta - 2.0) * PI);
    let p_v = 4.0 * k_i * d_b.powf(st.beta) * f * f;
    assert_close(tl[0].p_core.unwrap(), p_v * v_e, 1e-9, 0.0);
    assert_close(tl[0].b_peak.unwrap(), 0.5 * d_b, 1e-9, 0.0);
    // Open secondary: (almost) no current, no copper loss; primary R = 0.
    assert_close(tl[0].p_copper, 0.0, 0.0, 1e-18);
    // Magnetizing RMS of the triangle from 0 to ΔI and back: ΔI/√3.
    assert_close(tl[0].i_m_rms, d_i / 3f64.sqrt(), 1e-9, 0.0);
}

/// Galvanic paths: an isolated secondary is referenced (no error), the DC operating point sees
/// each winding as its resistance (v_k = R_k·i_k, no coupling at DC), and a part linked
/// neither galvanically nor magnetically to ground stays singular.
#[test]
fn dc_paths_and_operating_point() {
    let mut c = Circuit::new();
    let (p, q, sa, sb) = (
        c.add_node("p"),
        c.add_node("q"),
        c.add_node("sa"),
        c.add_node("sb"),
    );
    c.voltage_source("V1", p, G, Waveform::Dc { value: 10.0 })
        .resistor("R1", p, q, 4.0)
        .transformer(
            "T1",
            1e-3,
            &[
                winding(q, G, 1.0, 1.0, 1e-6),
                winding(sa, sb, 2.0, 0.5, 1e-6),
            ],
            None,
        )
        .resistor("RL", sa, sb, 3.0);
    // DC: I = 10 V/(4 + 1) Ω = 2 A through winding 1; the secondary carries nothing.
    let op = c.dc_operating_point().unwrap();
    assert_close(op.current("T1").unwrap(), 2.0, 1e-12, 0.0);
    assert_close(op.current("T1.2").unwrap(), 0.0, 0.0, 1e-12);
    assert_close(op.voltage(q), 2.0, 1e-12, 0.0);
    // Isolated secondary referenced at its lowest node.
    assert_close(op.voltage(sa), 0.0, 0.0, 1e-12);

    // A floating resistor that no transformer links to ground: singular as before.
    let f1 = c.add_node("f1");
    let f2 = c.add_node("f2");
    c.resistor("RF", f1, f2, 1.0);
    assert_eq!(c.dc_operating_point().unwrap_err(), Error::SingularMatrix);
}

/// Parameter and group checks of `Circuit::validate`.
#[test]
fn validation_of_transformer_groups() {
    let mut base = Circuit::new();
    let (a, b) = (base.add_node("a"), base.add_node("b"));
    let w = |t| winding(a, G, t, 0.0, 1e-6);
    let bad = |c: &Circuit| matches!(c.validate(), Err(Error::InvalidParameter(_)));

    let mut one = base.clone();
    one.transformer("T", 1e-3, &[w(1.0)], None);
    assert!(bad(&one), "one winding");
    let mut five = base.clone();
    five.transformer("T", 1e-3, &[w(1.0), w(1.0), w(1.0), w(1.0), w(1.0)], None);
    assert!(bad(&five), "five windings");
    let mut four = base.clone();
    four.transformer("T", 1e-3, &[w(1.0), w(2.0), w(3.0), w(4.0)], None);
    assert!(four.validate().is_ok());
    let mut no_leak = base.clone();
    no_leak.transformer("T", 1e-3, &[w(1.0), winding(b, G, 1.0, 0.0, 0.0)], None);
    assert!(bad(&no_leak), "zero leakage");
    let mut orphan = base.clone();
    orphan.add(
        "W",
        a,
        b,
        ElementKind::Winding {
            transformer: "nope".into(),
            turns: 1.0,
            r: 0.0,
            l_leak: 1e-6,
            i0: 0.0,
        },
    );
    assert!(bad(&orphan), "winding without transformer");
    let mut neg = base.clone();
    neg.transformer("T", -1.0, &[w(1.0), w(1.0)], None);
    assert!(bad(&neg), "negative L_m");
    let mut core = base;
    core.transformer(
        "T",
        1e-3,
        &[w(1.0), w(1.0)],
        Some(TransformerCore {
            steinmetz: SteinmetzParams {
                k: 1.0,
                alpha: 1.5,
                beta: 2.5,
            },
            a_e: 0.0,
            v_e: 1e-6,
        }),
    );
    assert!(bad(&core), "zero A_e");
}

/// Core loss of a sinusoidal magnetizing flux over the long steps of the adaptive engine
/// (SDIRK4 in a circuit without switches, #262). Primary (R = 0) on v = V̂·sin ωt, secondary
/// open through 1e12 Ω (n·V̂/1e12 Ω = 5e-12 A), initial current i(0) = −Î: the magnetizing
/// current is the steady sine i_m = −Î·cos ωt with Î = V̂/(ω·(L_m + L_σ1)) from the start, so
/// B̂ = L_m·Î/(N_1·A_e), and for a sinusoidal flux the iGSE equals the Steinmetz equation
/// P = k·f^α·B̂^β·V_e (Venkatachalam et al., COMPEL 2002: k_i is defined so that the iGSE
/// reduces to it for a sine). h_max = T/3.3 leaves the step to the error control (10 to 51
/// steps per period here). Tolerances: B̂ within 5·rel_tol (an amplitude error of the
/// solution and its interpolation, both of the order of rel_tol; measured at most 2.2·rel_tol);
/// P within β·5·rel_tol, because a relative amplitude error ε changes P by β·ε to first order
/// (P ∝ |dB/dt|^α·ΔB^(β−α)); measured at most 7.9·rel_tol. Before #262 (trapezoidal steps,
/// flux linear between the points) the error of P was 17 to 232·rel_tol over this range.
#[test]
fn sine_driven_core_loss_matches_closed_form() {
    let (v_hat, f, l_m, l_s1, n1, a_e, v_e) = (10.0, 10e3, 1e-3, 10e-6, 10.0, 50e-6, 5e-6);
    let st = SteinmetzParams {
        k: 3.0,
        alpha: 1.5,
        beta: 2.5,
    };
    let w = TAU * f;
    let i_hat = v_hat / (w * (l_m + l_s1));
    let b_hat = l_m * i_hat / (n1 * a_e);
    let p_expected = st.k * f.powf(st.alpha) * b_hat.powf(st.beta) * v_e;
    let mut c = Circuit::new();
    let (p, sa, sb) = (c.add_node("p"), c.add_node("sa"), c.add_node("sb"));
    let mut w1 = winding(p, G, n1, 0.0, l_s1);
    w1.i0 = -i_hat;
    c.voltage_source(
        "V1",
        p,
        G,
        Waveform::Sine {
            offset: 0.0,
            amplitude: v_hat,
            f,
            phase: 0.0,
        },
    )
    .transformer(
        "T1",
        l_m,
        &[w1, winding(sa, sb, 5.0, 0.1, 1e-6)],
        Some(TransformerCore {
            steinmetz: st,
            a_e,
            v_e,
        }),
    )
    .resistor("Rbig", sa, sb, 1e12);
    let t = 1.0 / f;
    for rel_tol in [1e-3, 1e-4, 1e-5, 1e-6] {
        let mut opts = SwitchingOptions::new(2.0 * t, t / 3.3);
        opts.rel_tol = rel_tol;
        let res = c.switching_transient(&opts, None).unwrap();
        assert!(res.steps_sdirk > 0 && res.smooth_sources);
        let tl = transformer_losses(&c, &res, (t, 2.0 * t)).unwrap();
        assert_close(tl[0].b_peak.unwrap(), b_hat, 5.0 * rel_tol, 0.0);
        assert_close(
            tl[0].p_core.unwrap(),
            p_expected,
            st.beta * 5.0 * rel_tol,
            0.0,
        );
    }
}

/// Core loss of a drifting flux in a run with SDIRK4 steps: the circuit of
/// `sine_driven_core_loss_matches_closed_form` with R_1 = 0.5 Ω and i(0) = 0, window
/// (T, 2T). The current is the steady sine of amplitude Î = V̂/|R_1 + jω(L_m + L_σ1)| plus a
/// decaying offset Î·sin φ·e^(−t/τ) (sin φ = 1 − 3e-5, τ = (L_m + L_σ1)/R_1 = 2.02 ms), which
/// drifts by 4.6 % of Î over the window. The iGSE is defined for a closed period: the drift is
/// removed as a linear ramp, so the flux is the sine plus the curvature of the offset against
/// its chord, at most Î·(T/τ)²/8 = 3.1e-4·Î; P = k·f^α·B̂^β·V_e then holds to
/// β·((T/τ)²/8 + 5·rel_tol) (the second term as in the drift-free test). Closing the drift by
/// the segment over the last sub-interval instead gave P 4 % to 27 % high (second review of
/// #262); measured now at most 4e-4.
#[test]
fn drifting_flux_core_loss_over_sdirk_steps() {
    let (v_hat, f, l_m, l_s1, n1, a_e, v_e, r1) = (10.0, 10e3, 1e-3, 10e-6, 10.0, 50e-6, 5e-6, 0.5);
    let st = SteinmetzParams {
        k: 3.0,
        alpha: 1.5,
        beta: 2.5,
    };
    let w = TAU * f;
    let l11 = l_m + l_s1;
    let i_hat = v_hat / (r1 * r1 + (w * l11).powi(2)).sqrt();
    let b_hat = l_m * i_hat / (n1 * a_e);
    let p_expected = st.k * f.powf(st.alpha) * b_hat.powf(st.beta) * v_e;
    let t = 1.0 / f;
    let tau = l11 / r1;
    let mut c = Circuit::new();
    let (p, sa, sb) = (c.add_node("p"), c.add_node("sa"), c.add_node("sb"));
    c.voltage_source(
        "V1",
        p,
        G,
        Waveform::Sine {
            offset: 0.0,
            amplitude: v_hat,
            f,
            phase: 0.0,
        },
    )
    .transformer(
        "T1",
        l_m,
        &[winding(p, G, n1, r1, l_s1), winding(sa, sb, 5.0, 0.1, 1e-6)],
        Some(TransformerCore {
            steinmetz: st,
            a_e,
            v_e,
        }),
    )
    .resistor("Rbig", sa, sb, 1e12);
    for rel_tol in [1e-5, 1e-7] {
        let mut opts = SwitchingOptions::new(2.0 * t, t / 3.3);
        opts.rel_tol = rel_tol;
        let res = c.switching_transient(&opts, None).unwrap();
        assert!(res.steps_sdirk > 0 && res.smooth_sources);
        let tl = transformer_losses(&c, &res, (t, 2.0 * t)).unwrap();
        let bound = st.beta * ((t / tau).powi(2) / 8.0 + 5.0 * rel_tol);
        assert_close(tl[0].p_core.unwrap(), p_expected, bound, 0.0);
    }
}
