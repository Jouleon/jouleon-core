//! DC operating point verification (P4-CORE-01). Expected values are solved by hand below.

mod common;

use common::assert_close;
use jouleon_core::circuit::{Circuit, NodeId, Waveform};
use jouleon_core::Error;

const GND: NodeId = NodeId::GROUND;

fn dc(v: f64) -> Waveform {
    Waveform::Dc { value: v }
}

/// 10 V → L1 → R1 = 1 kΩ → out → R2 = 3 kΩ → ground, C1 across R2.
/// DC: L shorted, C open → v_out = 10·3/(1+3) = 7.5 V, i = 10 V / 4 kΩ = 2.5 mA.
/// Source branch current (pos → neg through the source) is −2.5 mA (SPICE convention).
#[test]
fn divider_with_open_capacitor_and_shorted_inductor() {
    let mut c = Circuit::new();
    let (vin, mid, out) = (c.add_node("in"), c.add_node("mid"), c.add_node("out"));
    c.voltage_source("V1", vin, GND, dc(10.0))
        .inductor("L1", vin, mid, 1e-3, 0.0)
        .resistor("R1", mid, out, 1e3)
        .resistor("R2", out, GND, 3e3)
        .capacitor("C1", out, GND, 1e-6, 0.0);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(out), 7.5, 1e-12, 0.0);
    assert_close(op.voltage(mid), 10.0, 1e-12, 0.0);
    assert_close(op.current("L1").unwrap(), 2.5e-3, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), -2.5e-3, 1e-12, 0.0);
    assert_eq!(op.voltage(GND), 0.0);
}

/// Wheatstone bridge, 10 V on top node T. R1 = 1k T–a, R2 = 2k a–0, R3 = 3k T–b, R4 = 4k b–0,
/// R5 = 5k a–b. KCL ×10⁴ at a: 17a − 2b = 100; KCL ×6·10⁴ at b: −12a + 47b = 200
/// ⇒ 775b = 4600, b = 184/31 V, a = 204/31 V.
/// Source current = (10 − a)/1k + (10 − b)/3k = 444/93000 A, branch current is its negative.
#[test]
fn wheatstone_bridge() {
    let mut c = Circuit::new();
    let (t, a, b) = (c.add_node("T"), c.add_node("a"), c.add_node("b"));
    c.voltage_source("V1", t, GND, dc(10.0))
        .resistor("R1", t, a, 1e3)
        .resistor("R2", a, GND, 2e3)
        .resistor("R3", t, b, 3e3)
        .resistor("R4", b, GND, 4e3)
        .resistor("R5", a, b, 5e3);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(a), 204.0 / 31.0, 1e-12, 0.0);
    assert_close(op.voltage(b), 184.0 / 31.0, 1e-12, 0.0);
    assert_close(op.current("V1").unwrap(), -444.0 / 93000.0, 1e-12, 0.0);
}

/// 1 mA from ground into node x, 1 kΩ to ground: v_x = +1 V.
#[test]
fn current_source_direction() {
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.current_source("I1", GND, x, dc(1e-3))
        .resistor("R1", x, GND, 1e3);
    assert_close(c.dc_operating_point().unwrap().voltage(x), 1.0, 1e-12, 0.0);
}

#[test]
fn floating_node_is_singular() {
    // Node "f" connects only through a capacitor: no DC path to ground.
    let mut c = Circuit::new();
    let (x, f) = (c.add_node("x"), c.add_node("f"));
    c.voltage_source("V1", x, GND, dc(1.0))
        .resistor("R1", x, GND, 1e3)
        .capacitor("C1", x, f, 1e-6, 0.0);
    assert_eq!(c.dc_operating_point().unwrap_err(), Error::SingularMatrix);
}

/// Same checks on a circuit large enough for the sparse LU (K1, #248; the dense LU serves
/// fewer than 8 unknowns): a chain of 40 series resistors of 50 Ω from a 1 V source, with a
/// floating pair of nodes joined by a resistor and reached only through a capacitor. Then the
/// chain end grounded through R_g = 10 MΩ and the pair through 1 kΩ, which must be regular:
/// the far end is at V·R_g/(R_g + 40·50 Ω) by the divider rule, the pair at 0 V.
#[test]
fn floating_node_is_singular_in_a_large_circuit() {
    let build = |grounded: bool| {
        let mut c = Circuit::new();
        let nodes: Vec<NodeId> = (0..=40).map(|k| c.add_node(&format!("n{k}"))).collect();
        c.voltage_source("V1", nodes[0], GND, dc(1.0));
        for k in 1..=40 {
            c.resistor(&format!("R{k}"), nodes[k - 1], nodes[k], 50.0);
        }
        let (f1, f2) = (c.add_node("f1"), c.add_node("f2"));
        c.capacitor("C1", nodes[40], f1, 1e-6, 0.0)
            .resistor("Rf", f1, f2, 1e3);
        if grounded {
            c.resistor("Rg", nodes[40], GND, 10e6)
                .resistor("Rg2", f2, GND, 1e3);
        }
        (c, nodes[40], f1)
    };
    let (c, _, _) = build(false);
    // No DC path to ground at all except through the source: n0…n40 are fixed by V1, but f1
    // and f2 float.
    assert_eq!(c.dc_operating_point().unwrap_err(), Error::SingularMatrix);
    let (c, end, f1) = build(true);
    let op = c.dc_operating_point().unwrap();
    assert_close(op.voltage(end), 10e6 / (10e6 + 40.0 * 50.0), 1e-12, 0.0);
    assert_close(op.voltage(f1), 0.0, 0.0, 1e-15);
}

#[test]
fn voltage_source_loop_and_inductor_loop_are_singular() {
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.voltage_source("V1", x, GND, dc(1.0))
        .voltage_source("V2", x, GND, dc(1.0));
    assert_eq!(c.dc_operating_point().unwrap_err(), Error::SingularMatrix);
    // V source shorted by an inductor at DC.
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.voltage_source("V1", x, GND, dc(1.0))
        .inductor("L1", x, GND, 1e-3, 0.0);
    assert_eq!(c.dc_operating_point().unwrap_err(), Error::SingularMatrix);
}

#[test]
fn validation_names_parameter_and_range() {
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.resistor("R1", x, GND, -1.0);
    assert_eq!(
        c.dc_operating_point().unwrap_err(),
        Error::InvalidParameter("R1.r must be finite and > 0 Ω".into())
    );
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.resistor("R1", x, NodeId(2), 1.0);
    assert!(matches!(c.validate(), Err(Error::InvalidParameter(m)) if m.contains("[0, 1]")));
    let mut c = Circuit::new();
    let x = c.add_node("x");
    c.resistor("R1", x, GND, 1.0).resistor("R1", x, GND, 1.0);
    assert!(c.validate().is_err());
}
