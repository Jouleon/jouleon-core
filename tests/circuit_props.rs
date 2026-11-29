//! Property tests of the MNA circuit solver on random passive networks (P4-VER-02, issue #126).
//!
//! The expected behaviour comes from circuit theory and numerical analysis, not from the code:
//! - **DC:** capacitors open, inductors shorted (Ho, Ruehli, Brennan, IEEE Trans. Circuits
//!   Syst. 22(6), 1975). The expected operating point is an independent modified nodal solve
//!   written in this file (own stamps, own dense Gauss elimination with partial pivoting).
//! - **Lossless LC, trapezoidal rule:** for a linear system the trapezoidal rule is the Cayley
//!   transform and preserves every quadratic invariant exactly (Hairer, Lubich, Wanner,
//!   *Geometric Numerical Integration*, 2nd ed., §IV.2), so the stored energy is constant from
//!   step 1 on. Step 1 is backward Euler (documented on `Circuit::transient`); per normal mode
//!   it multiplies the energy by 1/(1 + (ω·h)²), so E₁ ∈ [E₀/(1 + (ω_max·h)²), E₀] with a
//!   Gershgorin bound on ω_max (the LTE of that one step).
//! - **Passivity (R ≥ 0):** with the trapezoidal rule, KCL and KVL hold for the step averages
//!   v̄ = (vₙ + vₙ₊₁)/2, ī, so Tellegen's theorem gives the exact discrete energy balance
//!   Eₙ − Eₙ₊₁ = h·Σ_R v̄_R²/R ≥ 0: the energy never rises. Backward Euler dissipates at least
//!   h·Σ_R v_R,1²/R in step 1.
//! - **Step / tolerance halving:** series RLC step response against its closed form
//!   (underdamped and overdamped, e.g. Nilsson & Riedel, *Electric Circuits*, ch. 8). Halving
//!   the fixed step h, or the LTE tolerances of the adaptive engine, never increases the error
//!   beyond the coarse run's per-step tolerance; the adaptive error stays below the
//!   accumulated LTE bound (energy-norm contractivity of TR on a passive circuit).
//! - **Node renumbering and element order** change nothing but round-off.
//!
//! Random networks come from a seed (SplitMix64) so that a failure prints a seed that rebuilds
//! the network. Case counts are small (debug-mode runtime), see [`config`].

mod common;

use jouleon_core::circuit::{
    Circuit, InitialCondition, IntegrationMethod, NodeId, SwitchingOptions, TransientOptions,
    TransientResult, Waveform,
};
use proptest::prelude::*;

/// Proptest configuration with `cases` cases and no failure persistence (see
/// `common::proptest_config`).
fn config(cases: u32) -> proptest::test_runner::Config {
    proptest::test_runner::Config {
        cases,
        ..common::proptest_config()
    }
}

// ---------------------------------------------------------------------------------------------
// Random numbers and random networks
// ---------------------------------------------------------------------------------------------

/// SplitMix64 (Steele, Lea, Flood, OOPSLA 2014): deterministic from the seed.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.unit()
    }
    /// Log-uniform in [a, b), a > 0.
    fn log_range(&mut self, a: f64, b: f64) -> f64 {
        (a.ln() + (b.ln() - a.ln()) * self.unit()).exp()
    }
    /// Uniform integer in [0, n).
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    /// Two distinct nodes of 0..=n (n ≥ 1).
    fn pair(&mut self, n: usize) -> (usize, usize) {
        let a = self.below(n + 1);
        (a, (a + 1 + self.below(n)) % (n + 1))
    }
    /// A random permutation of 0..n (Fisher–Yates).
    fn perm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        for k in (1..n).rev() {
            p.swap(k, self.below(k + 1));
        }
        p
    }
}

/// Union–find over node indices, to keep voltage sources and capacitors loop-free.
struct Forest(Vec<usize>);

impl Forest {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }
    fn root(&mut self, mut k: usize) -> usize {
        while self.0[k] != k {
            k = self.0[k];
        }
        k
    }
    /// Joins a and b; false if they were already connected (the edge would close a loop).
    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.root(a), self.root(b));
        self.0[ra] = rb;
        ra != rb
    }
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// Ω
    R(f64),
    /// H, initial current A
    L(f64, f64),
    /// F, initial voltage V
    C(f64, f64),
    /// V, DC
    V(f64),
    /// A, DC, flowing a → b through the source
    I(f64),
}

#[derive(Debug, Clone, Copy)]
struct Branch {
    /// Test node indices; 0 is ground.
    a: usize,
    b: usize,
    kind: Kind,
}

/// A netlist in test numbering: nodes 1..=nodes, 0 = ground.
#[derive(Debug, Clone)]
struct Net {
    nodes: usize,
    branches: Vec<Branch>,
}

impl Net {
    fn push(&mut self, a: usize, b: usize, kind: Kind) {
        self.branches.push(Branch { a, b, kind });
    }

    fn name(k: usize, br: &Branch) -> String {
        let p = match br.kind {
            Kind::R(_) => "R",
            Kind::L(..) => "L",
            Kind::C(..) => "C",
            Kind::V(_) => "V",
            Kind::I(_) => "I",
        };
        format!("{p}{k}")
    }

    /// Circuit with test node k (≥ 1) at `NodeId(perm[k − 1] + 1)` and the elements in the
    /// order `order` (indices into `branches`).
    fn circuit(&self, perm: &[usize], order: &[usize]) -> Circuit {
        let mut c = Circuit::new();
        c.nodes = vec![String::new(); self.nodes];
        for k in 1..=self.nodes {
            c.nodes[perm[k - 1]] = format!("n{k}");
        }
        for &j in order {
            let br = &self.branches[j];
            let (a, b) = (node(perm, br.a), node(perm, br.b));
            let name = Self::name(j, br);
            match br.kind {
                Kind::R(r) => c.resistor(&name, a, b, r),
                Kind::L(l, i0) => c.inductor(&name, a, b, l, i0),
                Kind::C(cap, v0) => c.capacitor(&name, a, b, cap, v0),
                Kind::V(v) => c.voltage_source(&name, a, b, Waveform::Dc { value: v }),
                Kind::I(i) => c.current_source(&name, a, b, Waveform::Dc { value: i }),
            };
        }
        c
    }

    fn identity(&self) -> (Vec<usize>, Vec<usize>) {
        (
            (0..self.nodes).collect(),
            (0..self.branches.len()).collect(),
        )
    }
}

fn node(perm: &[usize], k: usize) -> NodeId {
    if k == 0 {
        NodeId::GROUND
    } else {
        NodeId(perm[k - 1] + 1)
    }
}

/// Random DC-solvable network on 1…6 nodes: a resistive spanning tree to ground (each tree
/// edge a resistor or, 30 %, an inductor in series with a resistor through an extra node),
/// extra resistors, capacitors anywhere (open at DC), a forest of voltage sources (no loop of
/// sources) and current sources. Every node has a resistive path to ground and every loop with
/// an inductor contains its series resistor, so the DC system is regular.
fn dc_net(seed: u64) -> Net {
    let mut rng = Rng(seed);
    let n = 1 + rng.below(6);
    let mut net = Net {
        nodes: n,
        branches: Vec::new(),
    };
    let r = |rng: &mut Rng| Kind::R(rng.log_range(1e-2, 1e4));
    for k in 1..=n {
        let p = rng.below(k);
        if rng.unit() < 0.3 {
            net.nodes += 1;
            let m = net.nodes;
            let l = Kind::L(rng.log_range(1e-6, 1e-2), rng.range(-1.0, 1.0));
            net.push(k, m, l);
            let kind = r(&mut rng);
            net.push(m, p, kind);
        } else {
            let kind = r(&mut rng);
            net.push(k, p, kind);
        }
    }
    for _ in 0..rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        let kind = r(&mut rng);
        net.push(a, b, kind);
    }
    for _ in 0..rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        let kind = Kind::C(rng.log_range(1e-9, 1e-3), rng.range(-5.0, 5.0));
        net.push(a, b, kind);
    }
    let mut vf = Forest::new(n + 1);
    for _ in 0..rng.below(3) {
        let (a, b) = rng.pair(n);
        if vf.union(a, b) {
            net.push(a, b, Kind::V(rng.range(-100.0, 100.0)));
        }
    }
    for _ in 0..rng.below(4) {
        let (a, b) = rng.pair(n);
        net.push(a, b, Kind::I(rng.range(-10.0, 10.0)));
    }
    net
}

/// Random passive network without sources on 1…5 nodes, with initial energy: a spanning tree of
/// resistors and capacitors, extra resistors, extra capacitors only where they close no
/// capacitor loop, and inductors anywhere. Every node has an R/C path to ground and no loop is
/// made of capacitors only, so the t = 0 solve with capacitors as voltage sources and
/// inductors as current sources is regular. Ranges: R 1 Ω…1 kΩ, L 1 µH…1 mH, C 1 nF…1 µF.
fn rlc_net(seed: u64) -> Net {
    let mut rng = Rng(seed);
    let n = 1 + rng.below(5);
    let mut net = Net {
        nodes: n,
        branches: Vec::new(),
    };
    let mut cf = Forest::new(n + 1);
    let cap = |rng: &mut Rng| Kind::C(rng.log_range(1e-9, 1e-6), rng.range(-10.0, 10.0));
    let res = |rng: &mut Rng| Kind::R(rng.log_range(1.0, 1e3));
    for k in 1..=n {
        let p = rng.below(k);
        if rng.unit() < 0.5 {
            cf.union(k, p);
            let kind = cap(&mut rng);
            net.push(k, p, kind);
        } else {
            let kind = res(&mut rng);
            net.push(k, p, kind);
        }
    }
    for _ in 0..rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        let kind = res(&mut rng);
        net.push(a, b, kind);
    }
    for _ in 0..rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        if cf.union(a, b) {
            let kind = cap(&mut rng);
            net.push(a, b, kind);
        }
    }
    for _ in 0..1 + rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        let kind = Kind::L(rng.log_range(1e-6, 1e-3), rng.range(-1.0, 1.0));
        net.push(a, b, kind);
    }
    net
}

/// Random lossless LC network on 1…6 nodes: a capacitor from every node to ground and
/// inductors on a spanning tree plus extra edges (to ground allowed). Returns the network and
/// the Gershgorin bound ω_max² ≤ max_i (2/C_i)·Σ_(L at i) 1/L of the eigenvalues of C⁻¹·K
/// (K = inductive Laplacian; ω² are its eigenvalues), in rad/s.
fn lc_net(seed: u64) -> (Net, f64) {
    let mut rng = Rng(seed);
    let n = 1 + rng.below(6);
    let mut net = Net {
        nodes: n,
        branches: Vec::new(),
    };
    let mut c_node = vec![0.0; n + 1];
    for (k, c) in c_node.iter_mut().enumerate().skip(1) {
        *c = rng.log_range(1e-9, 1e-6);
        net.push(k, 0, Kind::C(*c, rng.range(-10.0, 10.0)));
    }
    let ind = |rng: &mut Rng, net: &mut Net, a: usize, b: usize| {
        net.push(
            a,
            b,
            Kind::L(rng.log_range(1e-6, 1e-3), rng.range(-1.0, 1.0)),
        );
    };
    for k in 1..=n {
        let p = rng.below(k);
        ind(&mut rng, &mut net, k, p);
    }
    for _ in 0..rng.below(n + 1) {
        let (a, b) = rng.pair(n);
        ind(&mut rng, &mut net, a, b);
    }
    let mut inv_l = vec![0.0; n + 1];
    for br in &net.branches {
        if let Kind::L(l, _) = br.kind {
            inv_l[br.a] += 1.0 / l;
            inv_l[br.b] += 1.0 / l;
        }
    }
    let w2 = (1..=n)
        .map(|k| 2.0 * inv_l[k] / c_node[k])
        .fold(0.0, f64::max);
    (net, w2.sqrt())
}

// ---------------------------------------------------------------------------------------------
// Independent reference: DC modified nodal analysis with dense Gauss elimination
// ---------------------------------------------------------------------------------------------

/// Solves A·x = b by Gauss elimination with partial pivoting (A row-major n×n).
fn gauss(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        a.swap(k, p);
        b.swap(k, p);
        assert!(a[k][k] != 0.0, "reference DC system is singular");
        for i in k + 1..n {
            let f = a[i][k] / a[k][k];
            if f != 0.0 {
                let pivot_row = a[k].clone();
                for (x, p) in a[i][k..].iter_mut().zip(&pivot_row[k..]) {
                    *x -= f * p;
                }
                b[i] -= f * b[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| a[k][j] * x[j]).sum();
        x[k] = (b[k] - s) / a[k][k];
    }
    x
}

/// DC operating point of `net` by MNA written here: node voltages (index k − 1 for node k, V)
/// and the current a → b of each voltage source and inductor (A, `None` for other branches).
fn reference_dc(net: &Net) -> (Vec<f64>, Vec<Option<f64>>) {
    let n = net.nodes;
    let extra: Vec<usize> = net
        .branches
        .iter()
        .enumerate()
        .filter(|(_, b)| matches!(b.kind, Kind::V(_) | Kind::L(..)))
        .map(|(j, _)| j)
        .collect();
    let dim = n + extra.len();
    let mut a = vec![vec![0.0; dim]; dim];
    let mut rhs = vec![0.0; dim];
    let idx = |k: usize| k.checked_sub(1);
    for (j, br) in net.branches.iter().enumerate() {
        let (ia, ib) = (idx(br.a), idx(br.b));
        match br.kind {
            Kind::R(r) => {
                let g = 1.0 / r;
                if let Some(p) = ia {
                    a[p][p] += g;
                }
                if let Some(q) = ib {
                    a[q][q] += g;
                }
                if let (Some(p), Some(q)) = (ia, ib) {
                    a[p][q] -= g;
                    a[q][p] -= g;
                }
            }
            Kind::C(..) => {}
            Kind::I(i) => {
                // i leaves node a, enters node b.
                if let Some(p) = ia {
                    rhs[p] -= i;
                }
                if let Some(q) = ib {
                    rhs[q] += i;
                }
            }
            Kind::V(_) | Kind::L(..) => {
                let row = n + extra.iter().position(|&e| e == j).unwrap();
                if let Some(p) = ia {
                    a[row][p] += 1.0;
                    a[p][row] += 1.0;
                }
                if let Some(q) = ib {
                    a[row][q] -= 1.0;
                    a[q][row] -= 1.0;
                }
                rhs[row] = match br.kind {
                    Kind::V(v) => v,
                    _ => 0.0, // inductor: short at DC
                };
            }
        }
    }
    let x = gauss(a, rhs);
    let mut cur = vec![None; net.branches.len()];
    for (m, &j) in extra.iter().enumerate() {
        cur[j] = Some(x[n + m]);
    }
    (x[..n].to_vec(), cur)
}

fn max_abs(v: impl IntoIterator<Item = f64>) -> f64 {
    v.into_iter().map(f64::abs).fold(0.0, f64::max)
}

fn r_min(net: &Net) -> f64 {
    net.branches
        .iter()
        .filter_map(|b| match b.kind {
            Kind::R(r) => Some(r),
            _ => None,
        })
        .fold(f64::INFINITY, f64::min)
}

/// Compares the Jouleon DC operating point of `net` (numbered by `perm`, elements in `order`)
/// with `(v_ref, i_ref)`. Tolerance 1e-8 of the voltage scale, and of the current scale plus
/// V/R_min for currents (reason: R spans 1e-2…1e4 Ω, condition number up to ≈ 1e6·n, so
/// round-off of an LU solve is ≈ 1e-10 relative; 1e-8 leaves margin and is still 1e6 below
/// any modelling error).
fn check_dc(net: &Net, perm: &[usize], order: &[usize], v_ref: &[f64], i_ref: &[Option<f64>]) {
    let c = net.circuit(perm, order);
    let op = c.dc_operating_point().unwrap();
    let vs = max_abs(v_ref.iter().copied()).max(1e-6);
    let is = max_abs(i_ref.iter().flatten().copied()) + vs / r_min(net);
    for k in 1..=net.nodes {
        common::assert_close(op.voltage(node(perm, k)), v_ref[k - 1], 0.0, 1e-8 * vs);
    }
    for (j, br) in net.branches.iter().enumerate() {
        if let Some(want) = i_ref[j] {
            let got = op.current(&Net::name(j, br)).unwrap();
            common::assert_close(got, want, 0.0, 1e-8 * is);
        }
    }
}

proptest! {
    #![proptest_config(config(128))]

    /// DC operating point of a random R/L/C/V/I network equals the independent MNA solve.
    #[test]
    fn dc_equals_independent_nodal_solve(seed in any::<u64>()) {
        let net = dc_net(seed);
        let (v_ref, i_ref) = reference_dc(&net);
        let (perm, order) = net.identity();
        check_dc(&net, &perm, &order, &v_ref, &i_ref);
    }

    /// Renumbering the nodes and reordering the elements leaves the DC operating point
    /// unchanged (same physical circuit).
    #[test]
    fn dc_invariant_under_node_renumbering(seed in any::<u64>(), shuffle in any::<u64>()) {
        let net = dc_net(seed);
        let (v_ref, i_ref) = reference_dc(&net);
        let mut rng = Rng(shuffle);
        let perm = rng.perm(net.nodes);
        let order = rng.perm(net.branches.len());
        check_dc(&net, &perm, &order, &v_ref, &i_ref);
    }
}

// ---------------------------------------------------------------------------------------------
// Transient: energy
// ---------------------------------------------------------------------------------------------

fn transient(net: &Net, perm: &[usize], h: f64, steps: usize) -> (Circuit, TransientResult) {
    let order: Vec<usize> = (0..net.branches.len()).collect();
    let c = net.circuit(perm, &order);
    let opts = TransientOptions {
        t_stop: h * steps as f64,
        h,
        method: IntegrationMethod::Trapezoidal,
        initial: InitialCondition::Elements,
    };
    let r = c.transient(&opts).unwrap();
    (c, r)
}

/// Voltage v_a − v_b (V) of branch `br` at time index k.
fn branch_v(r: &TransientResult, perm: &[usize], br: &Branch, k: usize) -> f64 {
    let v = |n: usize| match node(perm, n).0 {
        0 => 0.0,
        id => r.node_voltages[id - 1][k],
    };
    v(br.a) - v(br.b)
}

/// Stored energy Σ ½·C·v² + Σ ½·L·i² (J) at time index k.
fn energy(net: &Net, perm: &[usize], r: &TransientResult, k: usize) -> f64 {
    net.branches
        .iter()
        .enumerate()
        .map(|(j, br)| match br.kind {
            Kind::C(c, _) => 0.5 * c * branch_v(r, perm, br, k).powi(2),
            Kind::L(l, _) => 0.5 * l * r.current(&Net::name(j, br)).unwrap()[k].powi(2),
            _ => 0.0,
        })
        .sum()
}

/// Σ_R v_R²/R (W) with v the average of time indices k and k + 1 (`avg`) or at index k.
fn p_resistors(net: &Net, perm: &[usize], r: &TransientResult, k: usize, avg: bool) -> f64 {
    net.branches
        .iter()
        .filter_map(|br| match br.kind {
            Kind::R(res) => {
                let v = if avg {
                    0.5 * (branch_v(r, perm, br, k) + branch_v(r, perm, br, k + 1))
                } else {
                    branch_v(r, perm, br, k)
                };
                Some(v * v / res)
            }
            _ => None,
        })
        .sum()
}

proptest! {
    #![proptest_config(config(48))]

    /// Lossless LC network, trapezoidal rule: the energy is constant from step 1 on (TR keeps
    /// quadratic invariants of linear systems exactly; tolerance 1e-9·E₀ for round-off over
    /// 400 steps), and the backward-Euler start step loses at most the share
    /// 1 − 1/(1 + (ω_max·h)²) and gains nothing.
    #[test]
    fn lossless_lc_energy_conserved_by_trapezoidal(seed in any::<u64>(), wh in -3.0f64..0.0) {
        let (net, w_max) = lc_net(seed);
        let wh = 10f64.powf(wh); // ω_max·h in [1e-3, 1)
        let h = wh / w_max;
        let perm: Vec<usize> = (0..net.nodes).collect();
        let (_, r) = transient(&net, &perm, h, 400);
        let e0 = energy(&net, &perm, &r, 0);
        prop_assume!(e0 > 1e-15);
        let e1 = energy(&net, &perm, &r, 1);
        prop_assert!(e1 <= e0 * (1.0 + 1e-12), "BE step gained energy: {e0:e} -> {e1:e} J");
        let lower = e0 / (1.0 + wh * wh);
        prop_assert!(e1 >= lower * (1.0 - 1e-12),
            "BE step lost more than the LTE bound: E0 = {e0:e}, E1 = {e1:e}, bound {lower:e} J");
        for k in 2..r.times.len() {
            let ek = energy(&net, &perm, &r, k);
            prop_assert!((ek - e1).abs() <= 1e-9 * e0,
                "TR energy drift at step {k}: E1 = {e1:e}, E = {ek:e} J (E0 = {e0:e})");
        }
    }

    /// Passive RLC network (R > 0), trapezoidal rule: Eₙ − Eₙ₊₁ = h·Σ_R v̄²/R exactly
    /// (tolerance 1e-9·E₀, round-off), so the energy never rises; the BE start step dissipates
    /// at least h·Σ_R v_R,1²/R.
    #[test]
    fn passive_rlc_never_gains_energy(seed in any::<u64>(), h in -8.0f64..-4.0) {
        let net = rlc_net(seed);
        let h = 10f64.powf(h);
        let perm: Vec<usize> = (0..net.nodes).collect();
        let (_, r) = transient(&net, &perm, h, 300);
        let e: Vec<f64> = (0..r.times.len()).map(|k| energy(&net, &perm, &r, k)).collect();
        let e0 = e[0];
        prop_assume!(e0 > 1e-15);
        let tol = 1e-9 * e0;
        let be_diss = h * p_resistors(&net, &perm, &r, 1, false);
        prop_assert!(e0 - e[1] >= be_diss - tol,
            "BE step: E0 − E1 = {:e} J < h·ΣRi² = {be_diss:e} J", e0 - e[1]);
        for k in 1..e.len() - 1 {
            prop_assert!(e[k + 1] <= e[k] + tol, "energy rose at step {k}: {:e} -> {:e} J",
                e[k], e[k + 1]);
            let diss = h * p_resistors(&net, &perm, &r, k, true);
            prop_assert!((e[k] - e[k + 1] - diss).abs() <= tol,
                "discrete balance at step {k}: ΔE = {:e} J, h·Σv̄²/R = {diss:e} J",
                e[k] - e[k + 1]);
        }
    }

    /// Renumbering the nodes and reordering the elements leaves the transient waveforms
    /// unchanged (tolerance 1e-9 of the voltage / current scale: round-off of differently
    /// pivoted LU solves over 200 steps).
    #[test]
    fn transient_invariant_under_node_renumbering(seed in any::<u64>(), shuffle in any::<u64>()) {
        let net = rlc_net(seed);
        let h = 1e-7;
        let id: Vec<usize> = (0..net.nodes).collect();
        let order: Vec<usize> = (0..net.branches.len()).collect();
        let mut rng = Rng(shuffle);
        let perm = rng.perm(net.nodes);
        let shuffled = rng.perm(net.branches.len());
        let opts = TransientOptions {
            t_stop: 200.0 * h,
            h,
            method: IntegrationMethod::Bdf2,
            initial: InitialCondition::Elements,
        };
        let r0 = net.circuit(&id, &order).transient(&opts).unwrap();
        let r1 = net.circuit(&perm, &shuffled).transient(&opts).unwrap();
        prop_assert_eq!(r0.times.len(), r1.times.len());
        let vs = max_abs(r0.node_voltages.iter().flatten().copied()).max(1e-9);
        let is = max_abs(r0.branch_currents.iter().flatten().copied()).max(1e-12);
        for k in 1..=net.nodes {
            let (a, b) = (&r0.node_voltages[id[k - 1]], &r1.node_voltages[perm[k - 1]]);
            for (x, y) in a.iter().zip(b) {
                prop_assert!((x - y).abs() <= 1e-9 * vs, "node {k}: {x} vs {y} V");
            }
        }
        for name in &r0.branch_names {
            let (a, b) = (r0.current(name).unwrap(), r1.current(name).unwrap());
            for (x, y) in a.iter().zip(b) {
                prop_assert!((x - y).abs() <= 1e-9 * is, "{name}: {x} vs {y} A");
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Step and tolerance halving on the series RLC step response
// ---------------------------------------------------------------------------------------------

/// Series RLC: V_in (DC `v`) at `in`, R in → mid, L mid → out, C out → 0, all at rest at t = 0.
fn series_rlc(v: f64, r: f64, l: f64, c: f64) -> Circuit {
    let mut ckt = Circuit::new();
    let g = NodeId::GROUND;
    let n_in = ckt.add_node("in");
    let mid = ckt.add_node("mid");
    let out = ckt.add_node("out");
    ckt.voltage_source("V", n_in, g, Waveform::Dc { value: v });
    ckt.resistor("R", n_in, mid, r);
    ckt.inductor("L", mid, out, l, 0.0);
    ckt.capacitor("C", out, g, c, 0.0);
    ckt
}

/// Closed-form step response (v_C in V, i_L in A) of the series RLC from rest at time t (s).
/// α = R/(2L), ω₀² = 1/(LC). Underdamped (α < ω₀), ω_d = √(ω₀² − α²):
/// v_C = V·(1 − e^(−αt)·(cos ω_d t + α/ω_d·sin ω_d t)), i = V/(L·ω_d)·e^(−αt)·sin ω_d t.
/// Overdamped, s₁,₂ = −α ± √(α² − ω₀²): v_C = V·(1 + (s₂e^(s₁t) − s₁e^(s₂t))/(s₁ − s₂)),
/// i = V/(L·(s₁ − s₂))·(e^(s₁t) − e^(s₂t)).
fn rlc_exact(v: f64, r: f64, l: f64, c: f64, t: f64) -> (f64, f64) {
    let a = r / (2.0 * l);
    let w0 = 1.0 / (l * c).sqrt();
    if a < w0 {
        let wd = (w0 * w0 - a * a).sqrt();
        let e = (-a * t).exp();
        let (s, co) = (wd * t).sin_cos();
        (v * (1.0 - e * (co + a / wd * s)), v / (l * wd) * e * s)
    } else {
        let q = (a * a - w0 * w0).sqrt();
        let (s1, s2) = (-a + q, -a - q);
        let (e1, e2) = ((s1 * t).exp(), (s2 * t).exp());
        (
            v * (1.0 + (s2 * e1 - s1 * e2) / (s1 - s2)),
            v / (l * (s1 - s2)) * (e1 - e2),
        )
    }
}

/// Random series RLC: V 1…100 V, L 1 µH…1 mH, C 1 nF…10 µF, damping ratio ζ in [0.02, 0.9] or
/// [1.1, 5] (critical damping excluded: its closed form is a separate limit).
fn rlc_params(seed: u64) -> (f64, f64, f64, f64) {
    let mut rng = Rng(seed);
    let v = rng.range(1.0, 100.0);
    let l = rng.log_range(1e-6, 1e-3);
    let c = rng.log_range(1e-9, 1e-5);
    let zeta = if rng.unit() < 0.7 {
        rng.log_range(0.02, 0.9)
    } else {
        rng.range(1.1, 5.0)
    };
    // ζ = (R/2)·√(C/L)
    let r = 2.0 * zeta * (l / c).sqrt();
    (v, r, l, c)
}

/// Max error of v_C (V) and i_L (A) against the closed form over the given points.
fn rlc_errors(p: (f64, f64, f64, f64), times: &[f64], v_c: &[f64], i_l: &[f64]) -> (f64, f64) {
    let (v, r, l, c) = p;
    let mut e = (0.0f64, 0.0f64);
    for k in 0..times.len() {
        let (vx, ix) = rlc_exact(v, r, l, c, times[k]);
        e.0 = e.0.max((v_c[k] - vx).abs());
        e.1 = e.1.max((i_l[k] - ix).abs());
    }
    e
}

proptest! {
    #![proptest_config(config(32))]

    /// Fixed step: halving h never increases the error of the series RLC step response
    /// against its closed form, compared on the common time points k·h. Asymptotic regime
    /// (reason): TR's global error is O(h²) only once ω₀·h ≪ 1; with ≥ 400 steps over three
    /// natural periods ω₀·h ≤ 0.05 (and |s₂|·h ≤ 0.5 for ζ ≤ 5). Tolerance 1e-12·V (and of
    /// the current scale) for round-off.
    #[test]
    fn halving_fixed_step_never_increases_error(seed in any::<u64>(), n in 400usize..1200) {
        let p = rlc_params(seed);
        let (v, r, l, c) = p;
        let t_stop = 3.0 * 2.0 * std::f64::consts::PI * (l * c).sqrt();
        let ckt = series_rlc(v, r, l, c);
        let out = ckt.node("out").unwrap();
        // Errors on every `stride`-th point of a run with `steps` steps.
        let run = |steps: usize, stride: usize| {
            let opts = TransientOptions {
                t_stop,
                h: t_stop / steps as f64,
                method: IntegrationMethod::Trapezoidal,
                initial: InitialCondition::Elements,
            };
            let res = ckt.transient(&opts).unwrap();
            let pick = |u: &[f64]| u.iter().step_by(stride).copied().collect::<Vec<_>>();
            rlc_errors(
                p,
                &pick(&res.times),
                &pick(&res.voltage(out)),
                &pick(res.current("L").unwrap()),
            )
        };
        let (ev1, ei1) = run(n, 1);
        let (ev2, ei2) = run(2 * n, 2);
        let i_scale = v / r.min((l / c).sqrt());
        prop_assert!(ev2 <= ev1 + 1e-12 * v, "v_C error rose: {ev1:e} -> {ev2:e} V");
        prop_assert!(ei2 <= ei1 + 1e-12 * i_scale, "i_L error rose: {ei1:e} -> {ei2:e} A");
    }

    /// Adaptive step (`switching_transient`, no switches): each run stays within its
    /// accumulated LTE bound and halving rel_tol and abs_tol never raises the error by more
    /// than the coarse run's per-step tolerance.
    ///
    /// Bound (reason): TR is contractive in the energy norm ‖e‖² = ½C·e_v² + ½L·e_i² on a
    /// passive circuit (discrete energy balance above), so the global error is at most the sum
    /// of the local errors, steps_accepted·√(½C·tol_v² + ½L·tol_i²) with
    /// tol_x = abs_tol + rel_tol·max|x| (the acceptance test of the engine), and
    /// |e_v| ≤ √(2/C)·‖e‖, |e_i| ≤ √(2/L)·‖e‖.
    #[test]
    fn halving_lte_tolerance_never_increases_error(seed in any::<u64>(), tol in -6.0f64..-3.0) {
        let p = rlc_params(seed);
        let (v, r, l, c) = p;
        let tol = 10f64.powf(tol);
        let t_stop = 3.0 * 2.0 * std::f64::consts::PI * (l * c).sqrt();
        let ckt = series_rlc(v, r, l, c);
        let out = ckt.node("out").unwrap();
        let abs_tol = 1e-9;
        let run = |rel_tol: f64| {
            let opts = SwitchingOptions {
                rel_tol,
                abs_tol,
                ..SwitchingOptions::new(t_stop, t_stop / 20.0)
            };
            let res = ckt.switching_transient(&opts, None).unwrap();
            let vc = res.voltage(out);
            let il = res.current(&ckt, "L").unwrap().to_vec();
            let (ev, ei) = rlc_errors(p, &res.times, &vc, &il);
            let tv = abs_tol + rel_tol * max_abs(vc.iter().copied());
            let ti = abs_tol + rel_tol * max_abs(il.iter().copied());
            let g = res.steps_accepted as f64 * (0.5 * c * tv * tv + 0.5 * l * ti * ti).sqrt();
            (ev, ei, tv, ti, g * (2.0 / c).sqrt(), g * (2.0 / l).sqrt())
        };
        let (ev1, ei1, tv1, ti1, bv1, bi1) = run(tol);
        let (ev2, ei2, _, _, bv2, bi2) = run(0.5 * tol);
        prop_assert!(ev1 <= bv1 && ei1 <= bi1,
            "tol {tol:e}: error ({ev1:e} V, {ei1:e} A) above LTE bound ({bv1:e} V, {bi1:e} A)");
        prop_assert!(ev2 <= bv2 && ei2 <= bi2,
            "tol {:e}: error ({ev2:e} V, {ei2:e} A) above LTE bound ({bv2:e} V, {bi2:e} A)",
            0.5 * tol);
        prop_assert!(ev2 <= ev1 + tv1, "v_C error rose: {ev1:e} -> {ev2:e} V (tol {tv1:e})");
        prop_assert!(ei2 <= ei1 + ti1, "i_L error rose: {ei1:e} -> {ei2:e} A (tol {ti1:e})");
    }
}
