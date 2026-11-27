//! Property tests for Foster thermal models, thermal paths and the nodal network solver
//! (P1-VER-03).
//!
//! Expected behaviour:
//! - Foster: `Z_th(t) = Σ R_i (1 − exp(−t/τ_i))` is 0 at t = 0, non-decreasing in t, bounded by
//!   and tending to `R_th = Σ R_i` (Lutz et al., *Semiconductor Power Devices*, 2nd ed., ch. 12);
//! - a thermal path is a series chain: `T_j = T_a + P · (R_jc + R_cs + R_sa)`;
//! - nodal analysis `G v = i` with a symmetric G: the solution satisfies the equations
//!   (residual ≈ 0), is linear in the sources and reciprocal (transfer resistance r_ab = r_ba).

mod common;

use common::assert_close;
use jouleon_core::network::{solve_dense, Network};
use jouleon_core::thermal::{Foster, FosterElement, ThermalPath};
use jouleon_core::Error;
use proptest::prelude::*;

fn foster_strategy() -> impl Strategy<Value = Foster> {
    prop::collection::vec((0.0f64..2.0, 1e-6f64..10.0), 1..6).prop_map(|v| {
        Foster::new(
            v.into_iter()
                .map(|(r, tau)| FosterElement { r, tau })
                .collect(),
        )
        .unwrap()
    })
}

fn path_strategy() -> impl Strategy<Value = ThermalPath> {
    (foster_strategy(), 0.0f64..2.0, 0.0f64..5.0).prop_map(|(junction_case, r_cs, r_sa)| {
        ThermalPath {
            junction_case,
            r_case_sink: r_cs,
            r_sink_ambient: r_sa,
        }
    })
}

/// A random network that is never singular: every node has a resistance to ground (the
/// reference) plus random branches between nodes. Resistances in Ω (or K/W), sources in A (W).
#[derive(Debug, Clone)]
struct NetCase {
    n: usize,
    to_ground: Vec<f64>,
    branches: Vec<(usize, usize, f64)>,
    sources: Vec<f64>,
}

impl NetCase {
    fn build(&self, sources: &[f64]) -> Network {
        let mut net = Network::new(self.n);
        for (k, &r) in self.to_ground.iter().enumerate() {
            net.add_resistance(Some(k), None, r);
        }
        for &(a, b, r) in &self.branches {
            net.add_resistance(Some(a), Some(b), r);
        }
        for (k, &i) in sources.iter().enumerate() {
            net.add_current_source(Some(k), i);
        }
        net
    }

    /// Conductance matrix built independently from the branch list (stamp rule).
    fn g_matrix(&self) -> Vec<Vec<f64>> {
        let mut g = vec![vec![0.0; self.n]; self.n];
        for (k, &r) in self.to_ground.iter().enumerate() {
            g[k][k] += 1.0 / r;
        }
        for &(a, b, r) in &self.branches {
            g[a][a] += 1.0 / r;
            g[b][b] += 1.0 / r;
            g[a][b] -= 1.0 / r;
            g[b][a] -= 1.0 / r;
        }
        g
    }
}

fn net_strategy() -> impl Strategy<Value = NetCase> {
    (1usize..7).prop_flat_map(|n| {
        (
            prop::collection::vec(0.01f64..100.0, n),
            prop::collection::vec((0..n, 0..n, 0.01f64..100.0), 0..(2 * n)),
            prop::collection::vec(-100.0f64..100.0, n),
        )
            .prop_map(move |(to_ground, branches, sources)| NetCase {
                n,
                to_ground,
                // A branch from a node to itself carries no current; drop it.
                branches: branches.into_iter().filter(|(a, b, _)| a != b).collect(),
                sources,
            })
    })
}

proptest! {
    #![proptest_config(common::proptest_config())]

    // ---- Foster -----------------------------------------------------------------------------

    #[test]
    fn z_th_starts_at_zero(f in foster_strategy()) {
        prop_assert_eq!(f.z_th(0.0), 0.0);
    }

    #[test]
    fn z_th_is_non_decreasing_and_bounded(f in foster_strategy(), t in 0.0f64..100.0, dt in 0.0f64..100.0) {
        let (a, b) = (f.z_th(t), f.z_th(t + dt));
        prop_assert!(a <= b, "Z_th({t}) = {a} > Z_th({}) = {b}", t + dt);
        prop_assert!(b <= f.r_th() * (1.0 + 1e-14), "Z_th = {b} > R_th = {}", f.r_th());
        prop_assert!(a >= 0.0);
    }

    #[test]
    fn z_th_tends_to_r_th(f in foster_strategy()) {
        // t = 50 · τ_max: exp(−50) ≈ 2e-22, far below the 1e-12 tolerance.
        let tau_max = f.elements.iter().map(|e| e.tau).fold(0.0, f64::max);
        assert_close(f.z_th(50.0 * tau_max), f.r_th(), 1e-12, 1e-15);
        let sum: f64 = f.elements.iter().map(|e| e.r).sum();
        assert_close(f.r_th(), sum, 1e-14, 0.0);
    }

    #[test]
    fn foster_rejects_invalid_elements(
        r in 0.0f64..2.0, tau in 1e-6f64..10.0, which in 0usize..5, x in -10.0f64..0.0
    ) {
        // R must be ≥ 0, τ must be > 0; NaN is invalid for both.
        let e = match which {
            0 => FosterElement { r: x - 1e-9, tau },
            1 => FosterElement { r: f64::NAN, tau },
            2 => FosterElement { r, tau: x },
            3 => FosterElement { r, tau: f64::NAN },
            _ => FosterElement { r, tau: 0.0 },
        };
        let good = FosterElement { r: 1.0, tau: 1.0 };
        prop_assert!(Foster::new(vec![good, e]).is_err(), "{e:?}");
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B5 – Foster::new accepts infinite R or τ"]
    fn foster_rejects_infinite_elements(r in 0.0f64..2.0, tau in 1e-6f64..10.0, which in 0usize..2) {
        let e = if which == 0 {
            FosterElement { r: f64::INFINITY, tau }
        } else {
            FosterElement { r, tau: f64::INFINITY }
        };
        prop_assert!(Foster::new(vec![e]).is_err(), "{e:?}");
    }

    // ---- Thermal path -----------------------------------------------------------------------

    #[test]
    fn junction_temperature_is_series_sum(p_loss in 0.0f64..1000.0, t_a in -40.0f64..85.0, path in path_strategy()) {
        let r = path.junction_case.r_th() + path.r_case_sink + path.r_sink_ambient;
        assert_close(path.r_th_ja(), r, 1e-14, 0.0);
        assert_close(path.junction_temperature(p_loss, t_a), t_a + p_loss * r, 1e-12, 1e-12);
    }

    #[test]
    fn junction_temperature_rises_with_loss_and_resistance(
        path in path_strategy(), p_loss in 0.0f64..1000.0, dp in 0.0f64..1000.0,
        dr in 0.0f64..5.0, t_a in -40.0f64..85.0
    ) {
        let t0 = path.junction_temperature(p_loss, t_a);
        prop_assert!(t0 >= t_a);
        prop_assert!(t0 <= path.junction_temperature(p_loss + dp, t_a));
        let worse = ThermalPath { r_sink_ambient: path.r_sink_ambient + dr, ..path.clone() };
        prop_assert!(t0 <= worse.junction_temperature(p_loss, t_a));
    }

    #[test]
    fn thermal_path_agrees_with_network_solver(
        path in path_strategy(), p_loss in 0.0f64..1000.0, t_a in -40.0f64..85.0
    ) {
        // Same series chain as a 3-node thermal network: junction (0) – case (1) – sink (2) –
        // ambient (reference). Zero resistances are replaced by a tiny one so that G stays finite.
        let r = |x: f64| x.max(1e-9);
        let mut net = Network::new(3);
        net.add_resistance(Some(0), Some(1), r(path.junction_case.r_th()))
            .add_resistance(Some(1), Some(2), r(path.r_case_sink))
            .add_resistance(Some(2), None, r(path.r_sink_ambient))
            .add_current_source(Some(0), p_loss);
        let dt = net.solve().unwrap();
        // Up to 3e-9 K/W of the stand-in resistances times 1 kW → 3e-6 K.
        assert_close(t_a + dt[0], path.junction_temperature(p_loss, t_a), 1e-9, 1e-5);
    }

    // ---- Network solver ---------------------------------------------------------------------

    #[test]
    fn network_solution_satisfies_nodal_equations(case in net_strategy()) {
        let v = case.build(&case.sources).solve().unwrap();
        let g = case.g_matrix();
        let scale: f64 = case.sources.iter().map(|x| x.abs()).fold(1.0, f64::max);
        for (row, &i) in g.iter().zip(&case.sources) {
            let gv: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            assert_close(gv, i, 0.0, 1e-9 * scale);
        }
    }

    #[test]
    fn network_is_linear_in_sources(case in net_strategy(), k in -10.0f64..10.0) {
        let v = case.build(&case.sources).solve().unwrap();
        let scaled: Vec<f64> = case.sources.iter().map(|i| k * i).collect();
        let vk = case.build(&scaled).solve().unwrap();
        let scale: f64 = v.iter().map(|x| x.abs()).fold(1e-12, f64::max);
        for (a, b) in v.iter().zip(&vk) {
            assert_close(*b, k * a, 0.0, 1e-9 * scale * k.abs().max(1.0));
        }
    }

    #[test]
    fn network_is_reciprocal(case in net_strategy(), a in 0usize..6, b in 0usize..6) {
        // Reciprocity: 1 A into a gives the same potential at b as 1 A into b gives at a.
        let (a, b) = (a % case.n, b % case.n);
        let unit = |k: usize| (0..case.n).map(|j| if j == k { 1.0 } else { 0.0 }).collect::<Vec<_>>();
        let va = case.build(&unit(a)).solve().unwrap();
        let vb = case.build(&unit(b)).solve().unwrap();
        assert_close(va[b], vb[a], 1e-9, 1e-12);
    }

    #[test]
    fn network_potentials_have_sign_of_uniform_source(case in net_strategy(), i in 0.0f64..100.0) {
        // Passive network (all G > 0) fed only by non-negative injections: every potential is
        // ≥ 0 (maximum principle; temperatures never fall below ambient).
        let v = case.build(&vec![i; case.n]).solve().unwrap();
        for x in v {
            prop_assert!(x >= -1e-9, "{x}");
        }
    }

    #[test]
    fn network_matches_solve_dense(case in net_strategy()) {
        let v = case.build(&case.sources).solve().unwrap();
        let w = solve_dense(case.g_matrix(), case.sources.clone()).unwrap();
        let scale: f64 = w.iter().map(|x| x.abs()).fold(1e-12, f64::max);
        for (a, b) in v.iter().zip(&w) {
            assert_close(*a, *b, 0.0, 1e-9 * scale);
        }
    }

    #[test]
    fn network_is_deterministic(case in net_strategy()) {
        let a = case.build(&case.sources).solve().unwrap();
        let b = case.build(&case.sources).solve().unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        prop_assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn floating_node_is_singular(case in net_strategy()) {
        // An extra node with no branch at all has no path to the reference.
        let mut bigger = Network::new(case.n + 1);
        for (k, &r) in case.to_ground.iter().enumerate() {
            bigger.add_resistance(Some(k), None, r);
        }
        prop_assert_eq!(bigger.solve(), Err(Error::SingularMatrix));
    }

    #[test]
    fn non_finite_conductance_is_rejected(case in net_strategy(), which in 0usize..4) {
        // R = 0 gives an infinite conductance; NaN/±inf conductances are invalid too.
        let mut net = case.build(&case.sources);
        match which {
            0 => net.add_resistance(Some(0), None, 0.0),
            1 => net.add_conductance(Some(0), None, f64::NAN),
            2 => net.add_conductance(Some(0), None, f64::INFINITY),
            _ => net.add_resistance(Some(0), None, f64::NAN),
        };
        prop_assert!(net.solve().is_err());
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B6 – Network::solve accepts a non-finite current source and returns NaN/inf potentials"]
    fn non_finite_source_is_rejected(case in net_strategy(), which in 0usize..3) {
        let mut net = case.build(&case.sources);
        net.add_current_source(Some(0), [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][which]);
        let res = net.solve();
        prop_assert!(res.is_err(), "{res:?}");
    }

    #[test]
    #[ignore = "bug: #37 P1-CORE-08 B7 – Network::solve panics (index out of bounds) for a node index ≥ node_count"]
    fn out_of_range_node_is_an_error_not_a_panic(case in net_strategy(), extra in 0usize..3) {
        let mut net = case.build(&case.sources);
        net.add_resistance(Some(case.n + extra), None, 1.0);
        let res = std::panic::catch_unwind(|| net.solve());
        prop_assert!(matches!(res, Ok(Err(_))), "solve panicked or returned Ok");
    }
}
