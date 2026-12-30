//! Verification of the bidirectional resonant converters (V23-CORE-06): the first-harmonic
//! model (mode 1) of [`jouleon_core::topology::cllc`] and
//! [`jouleon_core::topology::bidirectional_cll`] against independent closed forms, and the
//! circuit templates (mode 3) against the FHA near resonance, the energy balance and a
//! snubber-free reference value.
//!
//! References:
//! - A. Hillers, D. Christen, J. Biela, "Design of a Highly Efficient Bidirectional Isolated
//!   LLC Resonant Converter", EPE-PEMC 2012, DOI 10.1109/EPEPEMC.2012.6397282: eq. (1)
//!   resonant frequency, eq. (2) R_ac = 8·n²·R/π², eq. (3) forward gain, eq. (6) reverse gain.
//! - R. L. Steigerwald, "A comparison of half-bridge resonant converter topologies", IEEE
//!   Trans. Power Electron. 3(2), 1988: first-harmonic approximation (fundamental amplitude
//!   (4/π)·V of a square wave, AC load resistance of a rectifier into a DC voltage).
//! - T network of the CLLC: series tank, magnetizing branch, referred secondary tank (ladder
//!   network solved by hand below with complex arithmetic, independent of the core's code).
//!
//! The tank values are those of Hillers et al. 2012 (V_dc = 450 V, n = 12.5,
//! L_s = L_p = 172 µH, C_s = 7.5 nF) and a symmetric 400 V CLLC (L_r = 30 µH, C_r = 37.5 nF,
//! L_m = 150 µH). The devices are the generic library parts `example-gan-650v` (primary) and
//! `example-si-100v` (secondary), values copied from `jouleon-library`.

use std::f64::consts::{PI, SQRT_2};

use jouleon_core::circuit::templates::{
    simulate_periodic, BidirectionalCllTemplate, CllcTemplate, JunctionTemperature, PeriodicResult,
    PeriodicTemplate, TemplateDevice, CLL_SECONDARY_LEAKAGE_REL, RESONANT_SS_TOL,
    RESONANT_SWITCH_NAMES, TEMPLATE_R_OFF,
};
use jouleon_core::circuit::{ElementKind, PeriodicMode, PeriodicOptions};
use jouleon_core::losses::MosfetParams;
use jouleon_core::topology::{
    BidirectionalCllOperatingPoint, CllcOperatingPoint, PowerDirection, RESONANT_SWITCHES,
};

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

/// `example-gan-650v` of the library (generic example part).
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

/// `example-si-100v` of the library (generic example part).
fn si() -> MosfetParams {
    MosfetParams {
        r_ds_on_25: 4.0e-3,
        r_ds_on_tc: 0.007,
        e_on_ref: 60e-6,
        e_off_ref: 40e-6,
        i_ref: 50.0,
        v_ref: 50.0,
        e_on_tc: 0.0,
        e_off_tc: 0.0,
        freewheel: Default::default(),
    }
}

/// Primary bridge `primary`, secondary bridge `secondary` (four each, position order).
fn switches(primary: &MosfetParams, secondary: &MosfetParams) -> Vec<MosfetParams> {
    let mut v = vec![primary.clone(); 4];
    v.extend(vec![secondary.clone(); 4]);
    v
}

fn devices(sw: &[MosfetParams]) -> Vec<TemplateDevice> {
    sw.iter()
        .map(|p| TemplateDevice::Mosfet {
            params: p.clone(),
            body_diode: None,
        })
        .collect()
}

/// Hillers et al. 2012 tank between 450 V and `v_bat` at `f_sw`.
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

/// Symmetric CLLC tank, n = 1, between 400 V and `v_2` at `f_sw`.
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

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Minimal complex arithmetic for the hand-written ladder network.
#[derive(Debug, Clone, Copy)]
struct Cx(f64, f64);

impl Cx {
    fn re(x: f64) -> Self {
        Cx(x, 0.0)
    }
    fn im(x: f64) -> Self {
        Cx(0.0, x)
    }
    fn add(self, o: Cx) -> Cx {
        Cx(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Cx) -> Cx {
        Cx(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Cx) -> Cx {
        Cx(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Cx) -> Cx {
        let d = o.0 * o.0 + o.1 * o.1;
        Cx(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn arg(self) -> f64 {
        self.1.atan2(self.0)
    }
}

/// Phasors of the ladder V_s → Z_d → (Z_m ∥ (Z_r + R)) → R, driven by V_s = 1 V (real):
/// (input current I_d, load current I_r, |V_R|/V_s).
fn ladder(z_d: Cx, z_m: Cx, z_r: Cx, r: f64) -> (Cx, Cx, f64) {
    let v_s = Cx::re(1.0);
    let z_load = z_r.add(Cx::re(r));
    // Z_m ∥ Z_load written as the admittance sum.
    let y_p = Cx::re(1.0).div(z_m).add(Cx::re(1.0).div(z_load));
    let z_p = Cx::re(1.0).div(y_p);
    let i_d = v_s.div(z_d.add(z_p));
    // Node voltage behind the driving tank, then the load branch.
    let v_p = v_s.sub(i_d.mul(z_d));
    let i_r = v_p.div(z_load);
    (i_d, i_r, i_r.mul(Cx::re(r)).abs())
}

/// Hillers et al. 2012, eq. (3): forward gain of the CLL tank.
fn hillers_eq3(k: f64, h: f64, q: f64) -> f64 {
    1.0 / ((q * (k - 1.0 / k)).powi(2) + (1.0 + 1.0 / h - 1.0 / (h * k * k)).powi(2)).sqrt()
}

/// Hillers et al. 2012, eq. (6): reverse gain of the CLL tank.
fn hillers_eq6(k: f64, q: f64) -> f64 {
    1.0 / ((q * (k - 1.0 / k)).powi(2) + 1.0).sqrt()
}

/// Mode-3 steady state at T_j = 25 °C with h_max = T/`h_div`, `ss_tol` =
/// [`RESONANT_SS_TOL`].
fn mode3(t: PeriodicTemplate, f_sw: f64, h_div: f64) -> PeriodicResult {
    let mut o = PeriodicOptions::new(PeriodicMode::Shooting, 1.0 / (h_div * f_sw));
    o.ss_tol = RESONANT_SS_TOL;
    simulate_periodic(&t, &JunctionTemperature::Fixed(25.0), &o).unwrap()
}

fn power(r: &PeriodicResult, name: &str) -> f64 {
    r.element_power.iter().find(|e| e.name == name).unwrap().p
}

/// Energy balance of a mode-3 result: the two DC sources against the dissipating elements
/// (switches, rectifier diodes, R_sn); the reactive elements average to zero in the
/// periodic steady state. Also the device conduction losses against the dissipation of the
/// switch elements.
fn assert_energy_balance(r: &PeriodicResult, what: &str) {
    let p_1 = power(r, "V_1");
    let p_2 = power(r, "V_2");
    let p_sw: f64 = RESONANT_SWITCH_NAMES.iter().map(|n| power(r, n)).sum();
    let p_sn = power(r, "R_sn");
    let imbalance = p_1 + p_2 + p_sw + p_sn;
    // The trapezoidal period averages of v·i of every element: KCL/KVL hold at every time
    // point, so the sum vanishes up to the steady-state residual (ss_tol = 1e-7 of the
    // states) and round-off; 1e-4 of the throughput is far above both.
    assert!(
        imbalance.abs() <= 1e-4 * p_1.abs(),
        "{what}: P_V1 = {p_1} W, P_V2 = {p_2} W, switches {p_sw} W, R_sn {p_sn} W"
    );
    // Conduction losses (on-state I²·r) against the dissipation of the switch elements, which
    // also holds the off-state leakage v²/R_off: at most (450 V)²/TEMPLATE_R_OFF per switch
    // (450 V is the largest DC voltage of these tests; the rectifiers have R_off = 1e12 Ω).
    let leak = 8.0 * 450.0_f64.powi(2) / TEMPLATE_R_OFF;
    let conduction: f64 = r.losses.devices.iter().map(|d| d.losses.conduction).sum();
    assert!(
        (conduction - p_sw).abs() <= 1e-3 * p_sw + leak,
        "{what}: conduction {conduction} W vs switch dissipation {p_sw} W"
    );
}

// ---------------------------------------------------------------------------------------------
// Mode 1: closed forms
// ---------------------------------------------------------------------------------------------

/// f_r = 1/(2π·√(L·C)) (Hillers et al. 2012, eq. 1); values by hand: √(172e-6·7.5e-9) =
/// 1.135782e-6 s → 140.1281 kHz; √(30e-6·37.5e-9) = 1.060660e-6 s → 150.0527 kHz.
#[test]
fn resonant_frequencies_match_the_closed_form() {
    assert!(
        rel(
            cll(36.0, 1e5, PowerDirection::Forward).f_r(),
            140_128.113_891_462
        ) < 1e-12
    );
    let o = cllc(380.0, 1e5, PowerDirection::Forward);
    assert!(rel(o.f_r1(), 150_052.719_359_518) < 1e-12);
    assert!(rel(o.f_r2(), 150_052.719_359_518) < 1e-12);
    // n = 2: the secondary tank L_r2 = L_r1/n², C_r2 = n²·C_r1 has the same resonance.
    let o2 = CllcOperatingPoint {
        n: 2.0,
        l_r2: 7.5e-6,
        c_r2: 150e-9,
        ..o
    };
    assert!(rel(o2.f_r2(), 150_052.719_359_518) < 1e-12);
}

/// The FHA operating point of the CLL satisfies Hillers et al. 2012, eq. (3) (forward) with
/// Q = Z_0/R_ac and R_ac from the transferred power via eq. (2): R_2 = V_2²/P,
/// R_ac = 8·n²·R_2/π². The currents follow from the ladder network by hand.
#[test]
fn cll_fha_satisfies_hillers_eq3_forward() {
    let z_0 = (172e-6_f64 / 7.5e-9).sqrt();
    for (v_bat, f) in [
        (36.0, 100e3),
        (36.0, 120e3),
        (36.0, 135e3),
        (48.0, 110e3),
        (30.0, 150e3),
        (24.0, 180e3),
    ] {
        let o = cll(v_bat, f, PowerDirection::Forward);
        let fha = o.fha().unwrap();
        let m = 12.5 * v_bat / 450.0;
        let r_2 = v_bat * v_bat / fha.p_out;
        let r_ac = 8.0 * 12.5 * 12.5 * r_2 / (PI * PI);
        let k = f / o.f_r();
        let m_eq3 = hillers_eq3(k, 1.0, z_0 / r_ac);
        assert!(
            rel(m_eq3, m) < 1e-9,
            "V_bat = {v_bat}, f = {f}: {m_eq3} vs {m}"
        );
        assert!(rel(fha.r_ac, r_ac) < 1e-9 && rel(fha.q, z_0 / r_ac) < 1e-9);
        assert_eq!(fha.gain, m);
        // Ladder currents for V_s = (4/π)·450 V: winding RMS, phase, power.
        let w = 2.0 * PI * f;
        let z_1 = Cx::im(w * 172e-6 - 1.0 / (w * 7.5e-9));
        let (i_d, i_r, gain) = ladder(z_1, Cx::im(w * 172e-6), Cx::re(0.0), r_ac);
        let v_s = 4.0 / PI * 450.0;
        assert!(rel(gain, m) < 1e-9);
        assert!(rel(fha.i_1_rms, v_s * i_d.abs() / SQRT_2) < 1e-9);
        assert!(rel(fha.i_2_rms, 12.5 * v_s * i_r.abs() / SQRT_2) < 1e-9);
        assert!(rel(fha.p_out, (v_s * i_r.abs()).powi(2) * r_ac / 2.0) < 1e-9);
        let phi = Cx::re(1.0).div(i_d).arg();
        assert!((fha.phi - phi).abs() < 1e-9 && fha.zvs == (phi > 0.0));
        assert!(rel(fha.i_in, fha.p_out / 450.0) < 1e-12);
        assert!(rel(fha.i_out, fha.p_out / v_bat) < 1e-12);
    }
}

/// Reverse (battery drives, L_p across the driving winding): Hillers et al. 2012, eq. (6)
/// with R_1 = V_1²/|P| and R_ac = 8·R_1/π²; M_rev = V_1/(n·V_2) < 1.
#[test]
fn cll_fha_satisfies_hillers_eq6_reverse() {
    let z_0 = (172e-6_f64 / 7.5e-9).sqrt();
    for (v_bat, f) in [(40.0, 150e3), (48.0, 150e3), (48.0, 160e3), (48.0, 170e3)] {
        let o = cll(v_bat, f, PowerDirection::Reverse);
        let fha = o.fha().unwrap();
        assert!(fha.p_out < 0.0, "reverse power is negative at port 2");
        let m = 450.0 / (12.5 * v_bat);
        let r_1 = 450.0 * 450.0 / -fha.p_out;
        let r_ac = 8.0 * r_1 / (PI * PI);
        let m_eq6 = hillers_eq6(f / o.f_r(), z_0 / r_ac);
        assert!(
            rel(m_eq6, m) < 1e-9,
            "V_bat = {v_bat}, f = {f}: {m_eq6} vs {m}"
        );
        assert!(rel(fha.i_out, fha.p_out / v_bat) < 1e-12 && fha.i_in < 0.0);
    }
}

/// The CLLC operating point satisfies the T-network gain (ladder by hand) in both
/// directions; the symmetric tank transfers the same power forward and reverse with the
/// voltages swapped; and a tank referred through n = 2 (L_r2/4, 4·C_r2, V_2/2) is the same
/// converter.
#[test]
fn cllc_fha_satisfies_the_t_network() {
    for (v_2, f, dir) in [
        (380.0, 140e3, PowerDirection::Forward),
        (390.0, 145e3, PowerDirection::Forward),
        (380.0, 162e3, PowerDirection::Forward),
        (420.0, 130e3, PowerDirection::Forward),
        (410.0, 145e3, PowerDirection::Reverse),
        (420.0, 135e3, PowerDirection::Reverse),
    ] {
        let o = cllc(v_2, f, dir);
        let fha = o.fha().unwrap();
        let w = 2.0 * PI * f;
        let z_t = Cx::im(w * 30e-6 - 1.0 / (w * 37.5e-9));
        let z_m = Cx::im(w * 150e-6);
        let (r_load, m, v_drive) = match dir {
            PowerDirection::Forward => (v_2 * v_2 / fha.p_out, v_2 / 400.0, 400.0),
            PowerDirection::Reverse => (400.0 * 400.0 / -fha.p_out, 400.0 / v_2, v_2),
        };
        let r_ac = 8.0 * r_load / (PI * PI);
        let (i_d, _, gain) = ladder(z_t, z_m, z_t, r_ac);
        assert!(
            rel(gain, m) < 1e-9,
            "{v_2} V, {f} Hz, {dir:?}: {gain} vs {m}"
        );
        let i_drive_rms = 4.0 / PI * v_drive * i_d.abs() / SQRT_2;
        let i_drive_fha = match dir {
            PowerDirection::Forward => fha.i_1_rms,
            PowerDirection::Reverse => fha.i_2_rms,
        };
        assert!(rel(i_drive_fha, i_drive_rms) < 1e-9);

        // Turn-on current of the driving bridge: −Î_d·sin φ with φ = arg(Z_in) = −arg(I_d)
        // of the ladder (I_d = 4/π·V_drive times the unit-source current, n = 1); the
        // receiving bridge switches at zero current.
        let i_d_amp = 4.0 / PI * v_drive * i_d.abs();
        let i_on_hand = i_d_amp * i_d.arg().sin();
        let l = o.losses(&switches(&gan(), &gan()), &[25.0; 8]).unwrap();
        for (k, s) in l.switches.iter().enumerate() {
            let driving = (k < 4) == (dir == PowerDirection::Forward);
            if driving {
                assert!(rel(s.i_turn_on, i_on_hand) < 1e-9, "{k}: {}", s.i_turn_on);
            } else {
                assert_eq!(s.i_turn_on, 0.0, "{k}");
            }
        }

        // Symmetry: the same tank seen from the other side.
        let (v_in, v_out, d2) = match dir {
            PowerDirection::Forward => (v_2, 400.0, PowerDirection::Reverse),
            PowerDirection::Reverse => (v_2, 400.0, PowerDirection::Forward),
        };
        let mirrored = CllcOperatingPoint {
            v_in,
            v_out,
            direction: d2,
            ..o
        };
        assert!(rel(mirrored.p_out().unwrap(), -fha.p_out) < 1e-9);

        // Referral through n = 2.
        let n2 = CllcOperatingPoint {
            n: 2.0,
            v_out: v_2 / 2.0,
            l_r2: 7.5e-6,
            c_r2: 150e-9,
            ..o
        };
        let f2 = n2.fha().unwrap();
        assert!(rel(f2.p_out, fha.p_out) < 1e-9);
        assert!(rel(f2.i_2_rms, 2.0 * fha.i_2_rms) < 1e-9);
    }
}

/// Mode-1 losses of the CLL at the nominal point (36 V, 102 kHz, ≈ 1.65 kW) with the example
/// parts, by hand: switch RMS = winding RMS/√2 (half-wave of a sinusoid: Î/2), conduction
/// I_rms²·R_25·(1 + TC·(T_j − 25 °C)); the driving current Î_d·sin(θ − φ) of the ladder
/// network (by hand, R_ac from eq. (2)) at the switching instants: i_on = −Î_d·sin φ,
/// i_off = +Î_d·sin φ. This point lies below resonance in the capacitive region (φ < 0, as
/// in the exact circuit, see `cll_switched_current_against_the_exact_circuit`): no turn-off
/// loss, a hard turn-on with E_on scaled linearly from the datasheet point, and no
/// switching loss of the synchronous rectifier.
#[test]
fn cll_mode1_losses_follow_the_hand_formulas() {
    let o = cll(36.0, 102e3, PowerDirection::Forward);
    let sw = switches(&gan(), &si());
    let t_j = [60.0, 61.0, 62.0, 63.0, 70.0, 71.0, 72.0, 73.0];
    let l = o.losses(&sw, &t_j).unwrap();
    let fha = l.fha;
    assert!(fha.p_out > 1.5e3 && fha.p_out < 1.8e3, "{}", fha.p_out);
    // Ladder by hand at the FHA load.
    let w = 2.0 * PI * 102e3;
    let r_ac = 8.0 * 12.5 * 12.5 * (36.0 * 36.0 / fha.p_out) / (PI * PI);
    let z_1 = Cx::im(w * 172e-6 - 1.0 / (w * 7.5e-9));
    let (i_d, _, _) = ladder(z_1, Cx::im(w * 172e-6), Cx::re(0.0), r_ac);
    let v_s = 4.0 / PI * 450.0;
    let phi = Cx::re(1.0).div(i_d).arg();
    assert!(phi < 0.0 && !fha.zvs, "capacitive: φ = {phi}");
    let i_off = v_s * i_d.abs() * phi.sin();
    assert!(rel(fha.i_turn_off, i_off) < 1e-9);
    assert!(rel(fha.i_switched, -i_off) < 1e-9);
    assert_eq!(l.switches.len(), RESONANT_SWITCHES);
    for (k, (s, &t)) in l.switches.iter().zip(&t_j).enumerate() {
        let (p, i_rms) = if k < 4 {
            (gan(), fha.i_1_rms / SQRT_2)
        } else {
            (si(), fha.i_2_rms / SQRT_2)
        };
        assert!(rel(s.i_rms, i_rms) < 1e-12, "{k}");
        let r = p.r_ds_on_25 * (1.0 + p.r_ds_on_tc * (t - 25.0));
        assert!(rel(s.losses.conduction, i_rms * i_rms * r) < 1e-12, "{k}");
        // Switching: hard turn-on at −i_off > 0 (capacitive), driving bridge only.
        if k < 4 {
            assert!(rel(s.i_turn_off, i_off) < 1e-9 && rel(s.i_turn_on, -i_off) < 1e-9);
            let e = 102e3 * gan().e_on_ref * (-i_off / 15.0) * (450.0 / 400.0);
            assert!(rel(s.losses.switching, e) < 1e-9, "{k}");
        } else {
            assert_eq!(s.losses.switching, 0.0);
        }
    }
    let sum: f64 = l.switch_totals().iter().sum();
    assert!(rel(l.total(), sum) < 1e-12);
}

/// Inductive operation above resonance: the CLL of the reference case
/// `topology/bidirectional-cll-fha` (450 V → 30 V, 150 kHz, R_DS(on) 50 mΩ / 4 mΩ, no
/// switching energies there): the README's hand value of the FHA switched current,
/// i_on = −6.029615 A (tank current lagging the bridge fundamental by 37.24°), and by
/// half-wave symmetry i_off = +6.029615 A; ZVS turn-on (no turn-on loss), turn-off loss
/// f·E_off·(i_off/I_ref)·(V/V_ref) with the example GaN part.
///
/// Against the exact ideal circuit at the same voltages and frequency (case
/// `topology/bidirectional-cll-time-domain`, oracle `tests/oracle/v23_resonant.py`:
/// i_on = −5.723538 A) the FHA value is 5.4 % high; the earlier magnetizing-peak model gave
/// n·V_2/(4·f_sw·L_p) = 3.634 A (36.5 % low). The CLLC template tank at 162 kHz (case
/// `cllc-fha` −5.803667 A against `cllc-time-domain` −6.022234 A) is 3.6 % low.
#[test]
fn cll_switched_current_against_the_exact_circuit() {
    let o = cll(30.0, 150e3, PowerDirection::Forward);
    let l = o.losses(&switches(&gan(), &si()), &[25.0; 8]).unwrap();
    let fha = l.fha;
    assert!(fha.zvs);
    assert!(rel(fha.i_switched, -6.029_615) < 1e-6, "{}", fha.i_switched);
    assert!(rel(fha.i_turn_off, 6.029_615) < 1e-6);
    let exact = 5.723_537_818_894_099;
    assert!(rel(fha.i_turn_off, exact) < 0.06);
    let s = &l.switches[0];
    assert_eq!(s.i_turn_on, fha.i_switched);
    let e = 150e3 * gan().e_off_ref * (fha.i_turn_off / 15.0) * (450.0 / 400.0);
    assert!(rel(s.losses.switching, e) < 1e-12);
    // CLLC template tank, 400 V → 380 V, 162 kHz.
    let c = cllc(380.0, 162e3, PowerDirection::Forward).fha().unwrap();
    assert!(rel(c.i_switched, -5.803_666_912_720_917) < 1e-6);
    assert!(rel(c.i_turn_off, 6.022_234_416_058_518) < 0.04);
}

/// Gains outside the FHA range give an error that names the remedy of the topology: in
/// reverse the CLL is a series-resonant tank behind L_p (Hillers et al. 2012, eq. (6):
/// M_rev = 1/√((Q·(k − 1/k))² + 1) ≤ 1), so V_1/(n·V_2) = 450/(12.5·30) = 1.2 has no solution
/// at any frequency; the CLLC exceeds a gain of 1 only below its series resonance
/// (f_r = 150.05 kHz), so 420 V/400 V at 162 kHz needs a lower f_sw.
///
/// Changed in v2.11.0 (issue #246, plan §1.3): the reverse CLL with M_rev ≥ 1 is an
/// `Error::Unsupported` naming the clamped modulation (Hillers 2012 eq. 8–20) instead of the
/// generic `InvalidParameter` ("cannot step up"), in mode 1 and in the template.
#[test]
fn unreachable_gains_name_the_topology_remedy() {
    let msg = |e: jouleon_core::Error| e.to_string();
    for f in [100e3, 150e3, 200e3] {
        let err = cll(30.0, f, PowerDirection::Reverse).fha().unwrap_err();
        assert!(matches!(err, jouleon_core::Error::Unsupported(_)), "{err}");
        let e = msg(err);
        assert!(
            e.contains("bidirectional CLL reverse with V_1 > n·V_2 needs the clamped modulation")
                && e.contains("Hillers 2012 eq. 8–20"),
            "{e}"
        );
        assert!(!e.contains("mode 3"), "{e}");
        let l = cll(30.0, f, PowerDirection::Reverse).losses(&switches(&gan(), &si()), &[25.0; 8]);
        assert!(matches!(l, Err(jouleon_core::Error::Unsupported(_))));
    }
    // V_1 = n·V_2 exactly (M_rev = 1) is the boundary: unsupported too.
    let err = cll(36.0, 150e3, PowerDirection::Reverse).fha().unwrap_err();
    assert!(matches!(err, jouleon_core::Error::Unsupported(_)), "{err}");
    let e = msg(cllc(420.0, 162e3, PowerDirection::Forward)
        .fha()
        .unwrap_err());
    assert!(e.contains("below the series resonance"), "{e}");
    // Reverse, V_1/(n·V_2) = 400/380 > 1: the same remedy on the driving (secondary) side.
    let e = msg(cllc(380.0, 162e3, PowerDirection::Reverse)
        .fha()
        .unwrap_err());
    assert!(e.contains("below the series resonance"), "{e}");
}

// ---------------------------------------------------------------------------------------------
// Mode 3: circuit templates
// ---------------------------------------------------------------------------------------------

/// Tolerance of the FHA gain against the gain implied by the mode-3 power near resonance
/// (|f_sw/f_r − 1| ≤ 0.035): the FHA neglects the harmonics of the square waves
/// (Steigerwald 1988: within a few per cent near resonance) and the snubber shifts the
/// rectifier commutation (template docs); 3 %.
const FHA_GAIN_TOL: f64 = 0.03;

/// Near-ideal switches for the comparison with the lossless FHA: r_on = 1e-4 Ω on the
/// primary bridge and 1e-4 Ω/n² on the secondary bridge (the same referred resistance).
fn near_ideal(n: f64) -> Vec<TemplateDevice> {
    (0..RESONANT_SWITCHES)
        .map(|k| TemplateDevice::Resistive {
            r_on: if k < 4 { 1e-4 } else { 1e-4 / (n * n) },
        })
        .collect()
}

/// CLL near f_r in both directions: energy balance, and the FHA gain eq. (3) / eq. (6) at
/// the load the circuit actually draws matches the imposed voltage ratio. (The gain, not the
/// power: near resonance the power between two stiff voltages is so sensitive to the gain
/// that a 2 % gain error is a factor 2 in power here, which is the FHA's limit, not a
/// defect of either model.)
#[test]
fn cll_mode3_matches_the_fha_gain_near_resonance() {
    let z_0 = (172e-6_f64 / 7.5e-9).sqrt();
    // Forward 33 V at k = 1.035 (M = 0.917).
    let o = cll(33.0, 145e3, PowerDirection::Forward);
    let t = BidirectionalCllTemplate::from_operating_point(&o, near_ideal(12.5)).unwrap();
    let pt = PeriodicTemplate::BidirectionalCll(t);
    let r = mode3(pt.clone(), o.f_sw, 100.0);
    assert_energy_balance(&r, "CLL forward");
    // Element power is absorbed power: V_2 absorbs the transferred power, the template's
    // simulated output power.
    let p_2 = power(&r, "V_2");
    assert!(p_2 > 0.0);
    assert_eq!(pt.simulated_p_out(&r), Some(p_2));
    let r_ac = 8.0 * 12.5 * 12.5 * (33.0 * 33.0 / p_2) / (PI * PI);
    let m = hillers_eq3(o.f_sw / o.f_r(), 1.0, z_0 / r_ac);
    assert!(
        rel(m, 12.5 * 33.0 / 450.0) < FHA_GAIN_TOL,
        "forward gain {m}"
    );

    // Reverse 40 V at k = 1.035 (M_rev = 0.9).
    let o = cll(40.0, 145e3, PowerDirection::Reverse);
    let t = BidirectionalCllTemplate::from_operating_point(&o, near_ideal(12.5)).unwrap();
    let pt = PeriodicTemplate::BidirectionalCll(t);
    let r = mode3(pt.clone(), o.f_sw, 100.0);
    assert_energy_balance(&r, "CLL reverse");
    let p_1 = power(&r, "V_1");
    assert!(p_1 > 0.0);
    assert_eq!(pt.simulated_p_out(&r), Some(p_1));
    let r_ac = 8.0 * (450.0 * 450.0 / p_1) / (PI * PI);
    let m = hillers_eq6(o.f_sw / o.f_r(), z_0 / r_ac);
    assert!(
        rel(m, 450.0 / (12.5 * 40.0)) < FHA_GAIN_TOL,
        "reverse gain {m}"
    );
}

/// CLLC near f_r in both directions: energy balance and the T-network gain at the load the
/// circuit draws.
#[test]
fn cllc_mode3_matches_the_fha_gain_near_resonance() {
    for (v_2, dir) in [
        (390.0, PowerDirection::Forward),
        (410.0, PowerDirection::Reverse),
    ] {
        let o = cllc(v_2, 145e3, dir);
        let t = CllcTemplate::from_operating_point(&o, near_ideal(1.0)).unwrap();
        let r = mode3(PeriodicTemplate::Cllc(t), o.f_sw, 100.0);
        assert_energy_balance(&r, &format!("CLLC {dir:?}"));
        let (p_recv, v_recv, m) = match dir {
            PowerDirection::Forward => (power(&r, "V_2"), v_2, v_2 / 400.0),
            PowerDirection::Reverse => (power(&r, "V_1"), 400.0, 400.0 / v_2),
        };
        assert!(p_recv > 0.0);
        let w = 2.0 * PI * o.f_sw;
        let z_t = Cx::im(w * 30e-6 - 1.0 / (w * 37.5e-9));
        let r_ac = 8.0 * v_recv * v_recv / p_recv / (PI * PI);
        let (_, _, gain) = ladder(z_t, Cx::im(w * 150e-6), z_t, r_ac);
        assert!(rel(gain, m) < FHA_GAIN_TOL, "{dir:?}: gain {gain} vs {m}");
    }
}

/// The paper's tank at the nominal point (36 V, 102 kHz, ≈ 1.65 kW) with the example parts in
/// mode 3: energy balance including the device losses, and the device losses split into the
/// conduction of every switch and the turn-off loss of the driving bridge only (the receiving
/// bridge is a synchronous rectifier without switching loss).
#[test]
fn cll_mode3_with_the_example_parts() {
    let o = cll(36.0, 102e3, PowerDirection::Forward);
    let sw = switches(&gan(), &si());
    let t = BidirectionalCllTemplate::from_operating_point(&o, devices(&sw)).unwrap();
    let r = mode3(PeriodicTemplate::BidirectionalCll(t), o.f_sw, 100.0);
    assert_energy_balance(&r, "CLL example parts");
    let d = &r.losses.devices;
    assert_eq!(d.len(), RESONANT_SWITCHES);
    for (k, l) in d.iter().enumerate() {
        assert!(l.losses.conduction > 0.0, "{k}");
        if k >= 4 {
            assert_eq!(l.losses.switching, 0.0, "{k}");
        }
    }
}

/// The snubber shifts the commutations by ∝ √C_sn (template docs), so the mode-3 power is
/// P(k) ≈ P_0 + a·√k. Richardson extrapolation from k = 1e-4 and k/4 removes the leading
/// term: P_0 ≈ 2·P(k/4) − P(k). References: the exact piecewise-analytic periodic steady
/// state of the ideal circuit (ideal switches and synchronous rectifiers, no snubber) from the
/// independent oracle of the verification task V23-VER-02 (`tests/oracle/v23_resonant_lib.py`,
/// reference cases `topology/cllc-time-domain` and `topology/bidirectional-cll-time-domain`):
/// CLLC 400 V → 380 V at 162 kHz, P = 1721.53 W; CLL 450 V → 30 V at 150 kHz, P = 1421.48 W.
/// Both points are very sensitive ((f/P)·dP/df ≈ −33 and ≈ −60), so they test the circuit, not
/// only the FHA (2986 W and 2272 W there). Tolerance 0.5 %: the integration error of
/// h_max = T/400, rel_tol = 1e-4 at this sensitivity, the O(k) rest of the extrapolation and
/// the CLL's secondary leakage ε·L_s.
#[test]
fn mode3_approaches_the_snubber_free_references() {
    let ideal = vec![TemplateDevice::Resistive { r_on: 1e-6 }; RESONANT_SWITCHES];
    let extrapolate = |build: &dyn Fn(f64) -> PeriodicTemplate, f_sw: f64| {
        let p = |k: f64| power(&mode3(build(k), f_sw, 400.0), "V_2");
        let (p_1, p_4) = (p(1e-4), p(2.5e-5));
        assert!(
            p_4 < p_1,
            "the snubber delays the rectifier and raises the power here"
        );
        (p_1, p_4, 2.0 * p_4 - p_1)
    };
    let o = cllc(380.0, 162e3, PowerDirection::Forward);
    let (p_1, p_4, p_0) = extrapolate(
        &|k| {
            let mut t = CllcTemplate::from_operating_point(&o, ideal.clone()).unwrap();
            t.k_snubber = k;
            PeriodicTemplate::Cllc(t)
        },
        o.f_sw,
    );
    assert!(
        rel(p_0, 1721.53) < 5e-3,
        "CLLC: P(1e-4) = {p_1}, P(2.5e-5) = {p_4}, P_0 = {p_0}"
    );
    let o = cll(30.0, 150e3, PowerDirection::Forward);
    let (p_1, p_4, p_0) = extrapolate(
        &|k| {
            let mut t = BidirectionalCllTemplate::from_operating_point(&o, ideal.clone()).unwrap();
            t.k_snubber = k;
            PeriodicTemplate::BidirectionalCll(t)
        },
        o.f_sw,
    );
    assert!(
        rel(p_0, 1421.48) < 5e-3,
        "CLL: P(1e-4) = {p_1}, P(2.5e-5) = {p_4}, P_0 = {p_0}"
    );
}

/// With a vanishing snubber and secondary leakage the template reproduces the exact ideal
/// circuit to the accuracy of the reference cases `topology/cllc-time-domain` and
/// `topology/bidirectional-cll-time-domain` (tolerance 1e-3): P = 1721.5341 W (CLLC 400 V →
/// 380 V, 162 kHz) and 1421.4786 W (CLL 450 V → 30 V, 150 kHz), from the independent oracle
/// (`tests/oracle/v23_resonant_lib.py`: matrix exponentials per mode, Newton shooting on the
/// half-wave symmetry, power balance to 1e-10).
///
/// The deviation is the snubber delay ∝ √`k_snubber` times (f/P)·dP/df (−33 and −46) plus, for
/// the CLL, the share ε of L_s on the secondary winding (ε = 1e-4 alone leaves 1.1e-3 at
/// k → 0): at `k_snubber` = 1e-8 and ε = 1e-6 the measured deviations are 5.9e-4 (CLLC) and
/// 1.3e-4 (CLL); the trapezoidal shift at h_max ≈ T/950 adds 1e-4 to 2e-4. A smaller
/// `k_snubber` makes the circuit so stiff that the step control gives up (h < h_min).
#[test]
fn mode3_with_a_vanishing_snubber_matches_the_exact_references() {
    let ideal = vec![TemplateDevice::Resistive { r_on: 1e-6 }; RESONANT_SWITCHES];
    let o = cllc(380.0, 162e3, PowerDirection::Forward);
    let mut t = CllcTemplate::from_operating_point(&o, ideal.clone()).unwrap();
    t.k_snubber = 1e-8;
    let p = power(&mode3(PeriodicTemplate::Cllc(t), o.f_sw, 950.0), "V_2");
    assert!(rel(p, 1721.5341460581587) < 1e-3, "CLLC: {p} W");

    let o = cll(30.0, 150e3, PowerDirection::Forward);
    let mut t = BidirectionalCllTemplate::from_operating_point(&o, ideal).unwrap();
    t.k_snubber = 1e-8;
    t.secondary_leakage_rel = 1e-6;
    let p = power(
        &mode3(PeriodicTemplate::BidirectionalCll(t.clone()), o.f_sw, 950.0),
        "V_2",
    );
    assert!(rel(p, 1421.4786263895119) < 1e-3, "CLL: {p} W");
    // The default share ε = 1e-4 leaves the 1.1e-3 floor: the field is what removes it.
    t.secondary_leakage_rel = CLL_SECONDARY_LEAKAGE_REL;
    let p = power(
        &mode3(PeriodicTemplate::BidirectionalCll(t), o.f_sw, 950.0),
        "V_2",
    );
    assert!(
        rel(p, 1421.4786263895119) > 1e-3,
        "CLL with ε = 1e-4: {p} W"
    );
}

/// `secondary_leakage_rel` must lie in (0, 1) and enters the netlist: L_σ1 = (1 − ε)·L_s.
#[test]
fn secondary_leakage_rel_is_validated_and_used() {
    let o = cll(36.0, 102e3, PowerDirection::Forward);
    let sw = switches(&gan(), &si());
    let mut t = BidirectionalCllTemplate::from_operating_point(&o, devices(&sw)).unwrap();
    for bad in [0.0, -1e-3, 1.0, f64::NAN] {
        t.secondary_leakage_rel = bad;
        assert!(t.validate().is_err(), "{bad}");
    }
    t.secondary_leakage_rel = 1e-3;
    let c = PeriodicTemplate::BidirectionalCll(t)
        .build(&[25.0; 8])
        .unwrap();
    let l_1 = c
        .circuit
        .elements
        .iter()
        .find_map(|e| match &e.kind {
            ElementKind::Transformer { l_leak, .. } => Some(*l_leak),
            _ => None,
        })
        .unwrap();
    assert!(rel(l_1, (1.0 - 1e-3) * 172e-6) < 1e-12);
}

/// The netlist of both templates: element order and the secondary-leakage split of the CLL
/// (L_σ1 = (1 − ε)·L_s, L_σ2 = ε·L_s/n²).
#[test]
fn template_netlists() {
    let sw = switches(&gan(), &si());
    let o = cll(36.0, 102e3, PowerDirection::Forward);
    let t = PeriodicTemplate::BidirectionalCll(
        BidirectionalCllTemplate::from_operating_point(&o, devices(&sw)).unwrap(),
    );
    let c = t.build(&[25.0; 8]).unwrap();
    let names: Vec<&str> = c.circuit.elements.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "V_1", "P_a+", "P_a-", "P_b+", "P_b-", "C_s", "T", "T.2", "S_c+", "S_c-", "S_d+",
            "S_d-", "C_sn", "R_sn", "V_2"
        ]
    );
    let eps = CLL_SECONDARY_LEAKAGE_REL;
    let leak = |name: &str| match &c
        .circuit
        .elements
        .iter()
        .find(|e| e.name == name)
        .unwrap()
        .kind
    {
        ElementKind::Transformer { l_leak, l_m, .. } => (*l_leak, *l_m),
        ElementKind::Winding { l_leak, .. } => (*l_leak, 0.0),
        k => panic!("{name}: {k:?}"),
    };
    let (l_1, l_m) = leak("T");
    assert!(rel(l_1, (1.0 - eps) * 172e-6) < 1e-12 && rel(l_m, 172e-6) < 1e-12);
    // Referred to the primary, L_σ1 + n²·L_σ2 = L_s.
    assert!(rel(l_1 + 12.5 * 12.5 * leak("T.2").0, 172e-6) < 1e-12);
    let reverse = PeriodicTemplate::Cllc(
        CllcTemplate::from_operating_point(
            &cllc(410.0, 145e3, PowerDirection::Reverse),
            devices(&switches(&gan(), &gan())),
        )
        .unwrap(),
    );
    let c = reverse.build(&[25.0; 8]).unwrap();
    let names: Vec<&str> = c.circuit.elements.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "V_1", "P_a+", "P_a-", "P_b+", "P_b-", "C_r1", "T", "T.2", "C_r2", "S_c+", "S_c-",
            "S_d+", "S_d-", "C_sn", "R_sn", "V_2"
        ]
    );
    assert_eq!(c.period, 1.0 / 145e3);
}

// ---------------------------------------------------------------------------------------------
// ZVS transition in the dead time (v2.11.0, issue #246)
// ---------------------------------------------------------------------------------------------

/// Residual voltage V_r (V) of the leg at the turn-on after the dead time `t_d` (s), written
/// out from the ideal leg (module docs of `topology::resonant`, "ZVS transition"): the tank
/// current Î·sin(φ − ωt) after the turn-off moves Q(t) = (Î/ω)·(cos(φ − ωt) − cos φ) into the
/// two output capacitances 2·C_oss of the leg, the body diodes clamp the swing at V, and after
/// the current zero t_0 = φ/ω the reversed current swings the node back.
fn residual_voltage(i_hat: f64, phi: f64, f: f64, v: f64, c_oss: f64, t_d: f64) -> f64 {
    let w = 2.0 * PI * f;
    let t_0 = phi / w;
    let q = |t: f64| (i_hat / w) * ((phi - w * t).cos() - phi.cos());
    let swing = (q(t_d.min(t_0)) / (2.0 * c_oss)).min(v);
    let back = if t_d > t_0 {
        (i_hat / w) * (1.0 - (w * (t_d - t_0)).cos()) / (2.0 * c_oss)
    } else {
        0.0
    };
    v - (swing - back).max(0.0)
}

/// Mode 1 with dead time and C_oss: c_oss = 0 or t_dead = 0 gives the earlier result bit for
/// bit; with both > 0 each driving switch adds f_sw·C_oss·V_r² (incomplete ZVS) with V_r from
/// [`residual_voltage`] at the FHA current amplitude Î = −i_switched/sin φ (driving-side
/// units) and the driving DC voltage; the receiving bridge is unchanged. Forward CLL of the
/// case `bidirectional-cll-fha` (450 V → 30 V, 150 kHz, φ = 37.24°, Î = 9.97 A) with
/// C_oss = 1 nF: t_d = 50 ns swings about 300 nC of Q_req = 900 nC (V_r ≈ 300 V), t_d = 300 ns
/// completes the swing (V_r = 0, no added loss). Reverse CLLC (400 V ← 420 V, 162 kHz): the
/// secondary bridge drives at V_2 with Î in secondary units.
#[test]
fn zvs_transition_in_mode1() {
    let sw = switches(&gan(), &si());
    let t_j = [25.0; 8];
    let base_op = cll(30.0, 150e3, PowerDirection::Forward);
    let base = base_op.losses(&sw, &t_j).unwrap();
    assert!(base.zvs.is_none());
    for (c_oss, t_dead) in [(1e-9, 0.0), (0.0, 50e-9)] {
        let op = BidirectionalCllOperatingPoint {
            c_oss,
            t_dead,
            ..base_op
        };
        assert_eq!(op.losses(&sw, &t_j).unwrap(), base);
    }
    let fha = base.fha;
    assert!(fha.phi > 0.0);
    let i_hat = -fha.i_switched / fha.phi.sin();
    for (t_d, partial) in [(50e-9, true), (300e-9, false)] {
        let op = BidirectionalCllOperatingPoint {
            c_oss: 1e-9,
            t_dead: t_d,
            ..base_op
        };
        let l = op.losses(&sw, &t_j).unwrap();
        let z = l.zvs.unwrap();
        let v_r = residual_voltage(i_hat, fha.phi, 150e3, 450.0, 1e-9, t_d);
        assert_eq!(v_r > 1.0, partial, "{v_r}");
        assert!(
            (z.v_residual - v_r).abs() <= 1e-9 * 450.0,
            "{} {v_r}",
            z.v_residual
        );
        assert!(rel(z.q_required, 2.0 * 1e-9 * 450.0) < 1e-12);
        for (k, (s, b)) in l.switches.iter().zip(&base.switches).enumerate() {
            let add = if k < 4 { 150e3 * 1e-9 * v_r * v_r } else { 0.0 };
            assert!(
                (s.losses.switching - b.losses.switching - add).abs() <= 1e-9 * (add + 1.0),
                "{k}"
            );
            assert_eq!(s.losses.conduction, b.losses.conduction);
        }
    }

    let rev = cllc(420.0, 162e3, PowerDirection::Reverse);
    let base = rev.losses(&sw, &t_j).unwrap();
    let fha = base.fha;
    assert!(fha.phi > 0.0, "{}", fha.phi);
    let i_hat = -fha.i_switched / fha.phi.sin();
    let op = CllcOperatingPoint {
        c_oss: 2e-9,
        t_dead: 30e-9,
        ..rev
    };
    let l = op.losses(&sw, &t_j).unwrap();
    let v_r = residual_voltage(i_hat, fha.phi, 162e3, 420.0, 2e-9, 30e-9);
    assert!(v_r > 1.0, "{v_r}");
    let z = l.zvs.unwrap();
    assert!((z.v_residual - v_r).abs() <= 1e-9 * 420.0);
    for (k, (s, b)) in l.switches.iter().zip(&base.switches).enumerate() {
        let add = if k >= 4 {
            162e3 * 2e-9 * v_r * v_r
        } else {
            0.0
        };
        assert!(
            (s.losses.switching - b.losses.switching - add).abs() <= 1e-9 * (add + 1.0),
            "{k}"
        );
    }
    // Invalid values are rejected by the operating point.
    let bad = CllcOperatingPoint { c_oss: -1e-9, ..op };
    assert!(matches!(
        bad.losses(&sw, &t_j),
        Err(jouleon_core::Error::InvalidParameter(_))
    ));
}

/// The reverse CLL template with V_1 ≥ n·V_2 is `Unsupported` like mode 1 (plan v2.11.0
/// §1.3: the 50 % square-wave drive cannot step up in reverse).
#[test]
fn reverse_cll_template_step_up_is_unsupported() {
    let op = cll(30.0, 150e3, PowerDirection::Reverse);
    let t = BidirectionalCllTemplate::from_operating_point(&op, devices(&switches(&gan(), &si())));
    assert!(
        matches!(t, Err(jouleon_core::Error::Unsupported(_))),
        "{t:?}"
    );
    let op = cll(40.0, 150e3, PowerDirection::Reverse);
    let t = BidirectionalCllTemplate::from_operating_point(&op, devices(&switches(&gan(), &si())));
    assert!(t.is_ok(), "{t:?}");
}

/// Generic example body diode (not a real part).
fn body_diode() -> jouleon_core::losses::DiodeParams {
    jouleon_core::losses::DiodeParams {
        t_j_ref: 25.0,
        v_f0_ref: 0.0,
        v_f0_tc: 0.0,
        r_f_ref: 1e-3,
        r_f_tc: 0.0,
        e_rec_ref: 0.0,
        recovery: None,
        e_scaling: jouleon_core::losses::EnergyScaling::linear(10.0, 400.0, 25.0),
    }
}

/// Mode 3 with dead time and C_oss (v2.11.0, plan §1.2): CLL 450 V → 30 V at 150 kHz (case
/// `bidirectional-cll-time-domain`, exact turn-on current −5.7235 A), t_dead = 100 ns,
/// C_oss = 1 nF on the driving bridge. In the circuit (no capacitances) the tank current
/// commutates at once to the body diode, which carries Q_d ≈ 5.7 A·100 ns ≈ 0.57 µC until
/// the switch turns on, against Q_req = 2·C_oss·450 V = 0.9 µC: the leg would have swung only
/// Q_d/(2·C_oss) ≈ 285 V, so each driving switch turns on at V_r = 450 V − Q_d/(2·C_oss) and
/// dissipates C_oss·V_r² per period. Here Q_d is integrated from the waveform of the body
/// diode of each driving switch by the test itself (trapezoid over the recorded points in the
/// dead time before the turn-on, from the gate timing of the template docs: P_a+ and P_b- turn
/// on at t_dead after the period start, P_a- and P_b+ at T/2 + t_dead), and the added
/// switching loss of the device model must be f_sw·C_oss·V_r² within 1 % (plan tolerance; the
/// remaining difference is the location of the diode turn-on in the recorded points). The
/// receiving bridge and the conduction losses are unchanged.
#[test]
fn mode3_dead_time_c_oss_turn_on_loss() {
    use jouleon_core::circuit::losses::circuit_losses;
    let (f, t_d, c_oss) = (150e3, 100e-9, 1e-9);
    let o = BidirectionalCllOperatingPoint {
        c_oss,
        ..cll(30.0, f, PowerDirection::Forward)
    };
    let sw = switches(&gan(), &si());
    let devs: Vec<TemplateDevice> = sw
        .iter()
        .map(|p| TemplateDevice::Mosfet {
            params: p.clone(),
            body_diode: Some(body_diode()),
        })
        .collect();
    let mut t = BidirectionalCllTemplate::from_operating_point(&o, devs).unwrap();
    t.t_dead = t_d;
    let r = mode3(PeriodicTemplate::BidirectionalCll(t), f, 400.0);
    let c = &r.template.circuit;
    let w = &r.solution.waveforms;
    let period = 1.0 / f;
    let specs0: Vec<_> = r
        .template
        .devices
        .iter()
        .map(|d| {
            let mut d = d.clone();
            d.c_oss = 0.0;
            d
        })
        .collect();
    assert!(r.template.devices[..4].iter().all(|d| d.c_oss == c_oss));
    let l0 = circuit_losses(c, w, (0.0, period), &specs0, &r.t_j).unwrap();
    // Trapezoidal ∫ i dt of a recorded current over the segments inside [a, b], widened by
    // 0.1 ns against the round-off of the event times (T/2 + t_d is not exactly
    // representable); the diode current is ~0 (off-state leakage) outside its conduction.
    let charge = |name: &str, a: f64, b: f64| {
        let i = w.current(c, name).unwrap();
        let ts = &w.times;
        let eps = 1e-3 * t_d;
        (1..ts.len())
            .filter(|&k| ts[k - 1] >= a - eps && ts[k] <= b + eps)
            .map(|k| 0.5 * (i[k] + i[k - 1]) * (ts[k] - ts[k - 1]))
            .sum::<f64>()
    };
    let starts = [0.0, 0.5 * period, 0.5 * period, 0.0];
    for (k, &t0) in starts.iter().enumerate() {
        let name = RESONANT_SWITCH_NAMES[k];
        let q_d = charge(&format!("{name}.body"), t0, t0 + t_d);
        let v_r = 450.0 - q_d / (2.0 * c_oss);
        let want = f * c_oss * v_r * v_r;
        let got = r.losses.devices[k].losses.switching - l0.devices[k].losses.switching;
        assert!(
            rel(got, want) < 1e-2,
            "{name}: {got} W vs {want} W (V_r {v_r} V)"
        );
        assert_eq!(
            r.losses.devices[k].losses.conduction,
            l0.devices[k].losses.conduction
        );
    }
    for k in 4..8 {
        assert_eq!(r.losses.devices[k].losses, l0.devices[k].losses, "{k}");
    }
    let mut bad = specs0.clone();
    bad[0].c_oss = -1e-9;
    assert!(matches!(
        circuit_losses(c, w, (0.0, period), &bad, &r.t_j),
        Err(jouleon_core::Error::InvalidParameter(_))
    ));
}
