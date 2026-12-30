//! Verification of the exact steady state of the resonant converters in mode 1
//! ([`jouleon_core::topology::resonant_exact`]).
//!
//! The expected values marked "oracle" come from `tests/oracle/v32_resonant_resistive.py` of the
//! umbrella repository jouleon/jouleon: the same circuit in currents and flux linkages, NumPy,
//! matrix exponential with Newton shooting, checked there against RK4, the power balance and, without
//! resistance, the older oracle `v23_resonant_lib.py`. The other expected values are closed forms or
//! the circuit simulation (mode 3).

use std::f64::consts::PI;

use jouleon_core::circuit::templates::{
    simulate_periodic, CllcTemplate, JunctionTemperature, PeriodicTemplate, TemplateDevice,
    RESONANT_SS_TOL,
};
use jouleon_core::circuit::{PeriodicMode, PeriodicOptions};
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::MosfetParams;
use jouleon_core::thermal::{Foster, FosterElement, HeatsinkDevice, SharedHeatsink};
use jouleon_core::topology::{
    BidirectionalCllOperatingPoint, CllcOperatingPoint, PowerDirection, RESONANT_SWITCHES,
};

use PowerDirection::{Forward, Reverse};

fn cllc(v_2: f64, f_sw: f64, direction: PowerDirection) -> CllcOperatingPoint {
    CllcOperatingPoint {
        v_in: 400.0,
        v_out: v_2,
        n: 1.0,
        l_r1: 30e-6,
        c_r1: 37.5e-9,
        l_r2: 30e-6,
        c_r2: 37.5e-9,
        l_m: 150e-6,
        f_sw,
        direction,
        c_oss: 0.0,
        t_dead: 0.0,
    }
}

fn cll(v_bat: f64, f_sw: f64, direction: PowerDirection) -> BidirectionalCllOperatingPoint {
    BidirectionalCllOperatingPoint {
        v_in: 450.0,
        v_out: v_bat,
        n: 12.5,
        c_s: 7.5e-9,
        l_s: 172e-6,
        l_p: 172e-6,
        f_sw,
        direction,
        c_oss: 0.0,
        t_dead: 0.0,
    }
}

fn mosfet(r: f64, e_on: f64, e_off: f64, i_ref: f64, v_ref: f64) -> MosfetParams {
    MosfetParams {
        r_ds_on_25: r,
        r_ds_on_tc: 0.004,
        e_on_ref: e_on,
        e_off_ref: e_off,
        i_ref,
        v_ref,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

fn bridges(primary: MosfetParams, secondary: MosfetParams) -> Vec<MosfetParams> {
    let mut v = vec![primary; 4];
    v.extend(vec![secondary; 4]);
    v
}

fn cllc_switches() -> Vec<MosfetParams> {
    let m = mosfet(0.05, 15e-6, 5e-6, 15.0, 400.0);
    bridges(m.clone(), m)
}

fn cll_switches() -> Vec<MosfetParams> {
    bridges(
        mosfet(0.1, 20e-6, 6e-6, 10.0, 450.0),
        mosfet(0.002, 1e-6, 1e-6, 50.0, 48.0),
    )
}

#[track_caller]
fn close(what: &str, a: f64, b: f64, rel: f64) {
    assert!((a - b).abs() <= rel * b.abs(), "{what}: {a} vs {b}");
}

/// Ideal switches: [f_sw, V_2, P_2, I_1, n·I_2 or I_2/n, I_m, i(0)] of the oracle, below and above
/// resonance, with one and two conduction states per half period.
#[test]
fn ideal_circuit_matches_the_oracle() {
    for [f, v, p, i_1, i_2, i_m, i_0] in [
        [
            132e3,
            380.0,
            5166.244413739709,
            15.394376387014162,
            15.625458762866913,
            2.7626768814103477,
            3.035561459549017,
        ],
        [
            140e3,
            380.0,
            7507.77717727349,
            22.07673698389274,
            22.354963378894432,
            2.626136565690238,
            5.970866131866937,
        ],
        [
            162e3,
            380.0,
            1721.5341460579546,
            5.829950834157177,
            4.9554241001313555,
            2.277057462634331,
            -6.022234416058332,
        ],
    ] {
        let s = cllc(v, f, Forward).steady_state(0.0, 0.0).unwrap();
        close("P", s.p_out, p, 1e-8);
        close("I_1", s.i_1_rms, i_1, 1e-8);
        close("I_2", s.i_2_rms, i_2, 1e-8);
        close("I_m", s.i_m_rms, i_m, 1e-8);
        close("i_0", s.i_switched, i_0, 1e-8);
        assert_eq!(s.zvs, i_0 < 0.0);
    }
    for [f, v, p, i_1, i_2, i_m, i_0] in [
        [
            102e3,
            36.0,
            1666.8080754596197,
            6.589367035138842,
            4.365949687053274,
            3.7015276031010282,
            6.345487233091773,
        ],
        [
            127e3,
            48.0,
            1683.0285663071588,
            5.696945505090706,
            3.4109337807240543,
            3.900163348061931,
            -5.810754810376278,
        ],
        [
            150e3,
            30.0,
            1421.478626389444,
            5.006470484011975,
            4.204075918400462,
            2.0979297572297693,
            -5.723537818894107,
        ],
    ] {
        let s = cll(v, f, Forward).steady_state(0.0, 0.0).unwrap();
        close("P", s.p_out, p, 1e-8);
        close("I_1", s.i_1_rms, i_1, 1e-8);
        close("I_2", s.i_2_rms, 12.5 * i_2, 1e-8);
        close("I_m", s.i_m_rms, i_m, 1e-8);
        close("i_0", s.i_switched, i_0, 1e-8);
    }
}

/// With R_DS(on) at 100 °C in the tank: losses, power and currents of the oracle, both directions.
#[test]
fn losses_with_resistance_match_the_oracle() {
    let t = [100.0; RESONANT_SWITCHES];
    let r = cllc(380.0, 140e3, Forward)
        .exact_losses(&cllc_switches(), &t)
        .unwrap();
    let s = r.state;
    close("P_2", s.p_out, 6970.191709008597, 1e-8);
    close("I_in", s.i_in, 17.70354652271242, 1e-8);
    close("I_1", s.i_1_rms, 20.57741961930369, 1e-8);
    close("I_2", s.i_2_rms, 20.788490586408546, 1e-8);
    close("I_m", s.i_m_rms, 2.638226469311434, 1e-8);
    close("i_on", r.switches[0].i_turn_on, 4.14117539170452, 1e-8);
    close(
        "switching",
        r.switches[0].losses.switching,
        0.5797645548386328,
        1e-8,
    );
    close("total", r.total(), 113.54595829586768, 1e-8);

    let r = cll(48.0, 127e3, Forward)
        .exact_losses(&cll_switches(), &t)
        .unwrap();
    let s = r.state;
    close("P_2", s.p_out, 1133.5054168167383, 1e-8);
    close("I_in", s.i_in, 2.5439518755421684, 1e-8);
    close("I_1", s.i_1_rms, 5.080609525513003, 1e-8);
    close("I_2", s.i_2_rms, 29.618253720478087, 1e-8);
    close("i_on", r.switches[0].i_turn_on, -6.144839752577529, 1e-8);
    close("total", r.total(), 13.145874333719526, 1e-8);

    let r = cll(40.0, 150e3, Reverse)
        .exact_losses(&cll_switches(), &t)
        .unwrap();
    let s = r.state;
    close("P_2", s.p_out, -3103.8728828053686, 1e-8);
    close("I_in", s.i_in, -6.724026755733576, 1e-8);
    close("I_1", s.i_1_rms, 7.375084499002054, 1e-8);
    close("I_2", s.i_2_rms, 110.86977476179368, 1e-8);
    close("i_on", r.switches[4].i_turn_on, -122.60917532781082, 1e-8);
    close(
        "switching",
        r.switches[4].losses.switching,
        0.30652293831952704,
        1e-8,
    );
    close("total", r.total(), 79.2869344786079, 1e-8);
}

/// Deterministic pseudo-random numbers in [0, 1) (LCG of Knuth's MMIX).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn log(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.next())
    }
}

/// Power balance P_d = P_r + R_1·I_1² + R_2·I_2² and the border of the operating range.
///
/// Without rectifier current the driving side is the series circuit L_d + L_m, C_d on a square wave;
/// its half-wave symmetric steady state is v_L(t) = V_d·cos(ω_1·t − θ)/cos θ with
/// ω_1 = 1/√((L_d + L_m)·C_d) and θ = ω_1·T/4. The open rectifier voltage is L_m/(L_d + L_m)·v_L, so
/// without resistance power flows if and only if its peak V_d·L_m/(L_d + L_m)/|cos θ| exceeds V_r. For
/// θ < π/2 a resistance lowers the peak; beyond (f_sw far below the resonance) it can also raise it.
#[test]
fn power_balance_and_operating_range_of_random_designs() {
    let mut g = Lcg(20261229);
    let (mut ok, mut none) = (0, 0);
    for _ in 0..3000 {
        let (l_r, c_r) = (g.log(1e-6, 1e-3), g.log(1e-9, 1e-6));
        let l_m = l_r * g.log(0.5, 50.0);
        let f = g.log(0.4, 2.5) / (2.0 * PI * (l_r * c_r).sqrt());
        let (v_1, n) = (g.log(20.0, 1000.0), g.log(0.1, 20.0));
        let v_2 = v_1 / n * g.log(0.5, 2.0);
        let z = (l_r / c_r).sqrt();
        let (r_1, r_2) = (z * g.log(1e-6, 0.1), z * g.log(1e-6, 0.1) / (n * n));
        let r = if g.next() < 0.5 {
            CllcOperatingPoint {
                v_in: v_1,
                v_out: v_2,
                n,
                l_r1: l_r,
                c_r1: c_r,
                l_r2: l_r / (n * n) * g.log(0.3, 3.0),
                c_r2: c_r * n * n * g.log(0.3, 3.0),
                l_m,
                f_sw: f,
                direction: Forward,
                c_oss: 0.0,
                t_dead: 0.0,
            }
            .steady_state(r_1, r_2)
        } else {
            BidirectionalCllOperatingPoint {
                v_in: v_1,
                v_out: v_2,
                n,
                c_s: c_r,
                l_s: l_r,
                l_p: l_m,
                f_sw: f,
                direction: Forward,
                c_oss: 0.0,
                t_dead: 0.0,
            }
            .steady_state(r_1, r_2)
        };
        let theta = 0.25 / f / ((l_r + l_m) * c_r).sqrt();
        let peak = v_1 * l_m / (l_r + l_m) / theta.cos().abs();
        let margin = peak / (n * v_2);
        match r {
            Ok(s) => {
                ok += 1;
                let loss = r_1 * s.i_1_rms.powi(2) + r_2 * s.i_2_rms.powi(2);
                let p_1 = v_1 * s.i_in;
                assert!(
                    (p_1 - s.p_out - loss).abs() < 1e-5 * p_1,
                    "balance: {p_1} {} {loss}",
                    s.p_out
                );
                assert!(
                    margin > 1.0 - 1e-6 || theta > 0.5 * PI,
                    "power below the border: {margin}"
                );
            }
            Err(e) => {
                none += 1;
                assert!(e.to_string().contains("no power"), "{e}");
                // Close to a no-load resonance (cos θ → 0) the resistance limits the peak.
                assert!(
                    margin < 1.0 + 1e-3 || theta.cos().abs() < 0.2,
                    "no power at margin {margin}, cos θ = {}",
                    theta.cos()
                );
            }
        }
    }
    assert!(ok > 1000 && none > 500, "{ok} {none}");
}

/// Mode 3 of the CLLC with a negligible snubber and the same on-resistances.
#[test]
fn agrees_with_the_circuit_simulation() {
    let sw: Vec<MosfetParams> = cllc_switches();
    for f in [140e3, 162e3] {
        let o = cllc(380.0, f, Forward);
        let mut t = CllcTemplate::from_operating_point(
            &o,
            sw.iter()
                .map(|p| TemplateDevice::Mosfet {
                    params: p.clone(),
                    body_diode: None,
                })
                .collect(),
        )
        .unwrap();
        // The delay of the snubber shifts the power by a term ∝ √k_snubber (docs of the template).
        t.k_snubber = 1e-8;
        let mut opt = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (400.0 * f));
        opt.ss_tol = RESONANT_SS_TOL;
        let r = simulate_periodic(
            &PeriodicTemplate::Cllc(t),
            &JunctionTemperature::Fixed(100.0),
            &opt,
        )
        .unwrap();
        let p_2 = r.element_power.iter().find(|e| e.name == "V_2").unwrap().p;
        let conduction: f64 = r.losses.devices.iter().map(|d| d.losses.conduction).sum();
        let e = o.exact_losses(&sw, &[100.0; 8]).unwrap();
        close("P", e.state.p_out, p_2, 5e-3);
        let c: f64 = e.switches.iter().map(|s| s.losses.conduction).sum();
        close("conduction", c, conduction, 5e-3);
    }
}

/// ZVS charge: ∫ of the tank current of the oracle over a dead time of 100 ns (ideal switches,
/// 162 kHz), E = C_oss·V_r² for the incomplete swing and none for the complete one.
#[test]
fn zvs_charge_is_the_integral_of_the_exact_current() {
    let q = 5.065485737699095e-07;
    let ideal = bridges(
        mosfet(1e-12, 0.0, 0.0, 15.0, 400.0),
        mosfet(1e-12, 0.0, 0.0, 15.0, 400.0),
    );
    let o = CllcOperatingPoint {
        c_oss: 1e-9,
        t_dead: 100e-9,
        ..cllc(380.0, 162e3, Forward)
    };
    let z = o.exact_losses(&ideal, &[25.0; 8]).unwrap().zvs.unwrap();
    close("Q", z.q_available, q, 1e-6);
    let v = 400.0 - q / 2e-9;
    close("V_r", z.v_residual, v, 1e-6);
    close("E", z.e_on, 1e-9 * v * v, 2e-6);
    assert!(z.t_transition.is_none() && !z.margin_within_fha_error);
    // Q_req = 2·C·V = 277.2596 nC is reached after 50 ns (oracle).
    let o = CllcOperatingPoint {
        c_oss: 2.7725959034058616e-07 / 800.0,
        ..o
    };
    let z = o.exact_losses(&ideal, &[25.0; 8]).unwrap().zvs.unwrap();
    close("t", z.t_transition.unwrap(), 50e-9, 1e-5);
    assert_eq!((z.v_residual, z.e_on), (0.0, 0.0));
}

/// The coupled solutions fulfil their own thermal equations.
#[test]
fn coupled_solutions_are_consistent() {
    let (o, sw) = (cllc(380.0, 162e3, Forward), cllc_switches());
    let opt = FixedPointOptions::default();
    let r = o.exact_losses_coupled(&sw, &[2.0; 8], 40.0, &opt).unwrap();
    let again = o.exact_losses(&sw, &r.t_j).unwrap();
    for (k, s) in again.switches.iter().enumerate() {
        assert!((r.t_j[k] - 40.0 - 2.0 * s.losses.total()).abs() < 1e-2);
    }
    let sink = SharedHeatsink {
        devices: vec![
            HeatsinkDevice {
                junction_case: Foster::new(vec![FosterElement { r: 0.5, tau: 0.1 }]).unwrap(),
                r_case_sink: 0.3,
            };
            8
        ],
        r_sink_ambient: 1.0,
    };
    let r = o
        .exact_losses_coupled_shared_heatsink(&sw, &sink, 40.0, &opt)
        .unwrap();
    let total = o.exact_losses(&sw, &r.temperatures.t_j).unwrap().total();
    assert!((r.temperatures.t_sink - 40.0 - total).abs() < 1e-2);
}

#[test]
fn invalid_input_is_an_error() {
    let o = cllc(380.0, 162e3, Forward);
    for r in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(o.steady_state(r, 0.0).is_err() && o.steady_state(0.0, r).is_err());
    }
    // A gain that the tank cannot reach at this frequency.
    let e = cllc(800.0, 250e3, Forward)
        .steady_state(0.0, 0.0)
        .unwrap_err();
    assert!(e.to_string().contains("no power"), "{e}");
    assert!(o.exact_losses(&cllc_switches()[..7], &[25.0; 8]).is_err());
    assert!(o.exact_losses(&cllc_switches(), &[25.0; 7]).is_err());
}
