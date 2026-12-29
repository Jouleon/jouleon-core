//! Time integration of the detailed transient: TR-BDF2 with Newton iterations.
//!
//! Only the devices are non-linear, and each of them acts on the circuit through at most two ports
//! (gate-source and drain-source). Newton therefore runs on the port voltages alone: the matrix of
//! the circuit is factorised once per step ([`Reference`]), and a linearisation of the devices that
//! differs from the factorised one is a correction of low rank (Sherman-Morrison-Woodbury formula;
//! Golub & Van Loan, *Matrix Computations*, 4th ed., §2.1.4). The iterates are those of a Newton
//! method on all unknowns.

use super::model::{Bipolar, Channel, DiodeAt};
use super::{
    CapacitanceCurve, DetailedCircuit, DetailedOptions, DetailedResult, DeviceKind, DeviceTrace,
};
use crate::circuit::analysis::layout;
use crate::circuit::lu::Lu;
use crate::circuit::stamp::{History, MnaSystem, StepMethod};
use crate::circuit::transformer::Magnetics;
use crate::circuit::{Control, ElementKind, NodeId, Progress, Waveform};
use crate::{Error, Result};

/// Diagonal coefficient d = 1 − √2/2 of TR-BDF2 and of the two-stage SDIRK method.
const D: f64 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
/// Weight w = √2/4 of the first two stages of TR-BDF2.
const W: f64 = 0.5 * std::f64::consts::FRAC_1_SQRT_2;

/// Newton iterations per stage before the step is retaken shorter (count).
const MAX_NEWTON: usize = 25;
/// Largest entry of Z·ΔG (dimensionless, [`Reference`]) for which a changed linearisation of the
/// devices is a correction of the factorised one, and largest ratio of an entry of I + Z·ΔG to the
/// pivot of its row. The first one is large when a device conducts much more than in the factorised
/// matrix, the second one when it conducts much less and nothing else holds its nodes. The
/// correction loses about as many digits as these numbers have; beyond them the circuit is factorised
/// again, which also finds a singular circuit.
const MAX_CORRECTION: f64 = 1e5;
/// Newton tolerance as a fraction of the local error tolerance (dimensionless).
const NEWTON_FRACTION: f64 = 1e-3;
/// Largest growth of the step length per step (dimensionless).
const MAX_GROWTH: f64 = 3.0;
/// First step after a start or a kink of a source, as a fraction of the time to the next one.
const RESTART_FRACTION: f64 = 1e-4;

/// [`CapacitanceCurve`] with the charge at every point.
struct Curve {
    points: Vec<(f64, f64)>,
    q: Vec<f64>,
}

impl Curve {
    fn new(c: &CapacitanceCurve) -> Result<Self> {
        Ok(Self {
            q: c.points
                .iter()
                .map(|p| c.charge(p.0))
                .collect::<Result<_>>()?,
            points: c.points.clone(),
        })
    }

    /// Charge (C) and differential capacitance (F) at `v` (V).
    fn at(&self, v: f64) -> (f64, f64) {
        let p = &self.points;
        let k = p.partition_point(|&(x, _)| x <= v);
        let last = p.len() - 1;
        if k == 0 || k > last {
            let j = if k == 0 { 0 } else { last };
            return (self.q[j] + p[j].1 * (v - p[j].0), p[j].1);
        }
        let ((v0, c0), (v1, c1)) = (p[k - 1], p[k]);
        let u = v - v0;
        let c = c0 + (c1 - c0) * u / (v1 - v0);
        (self.q[k - 1] + 0.5 * (c0 + c) * u, c)
    }
}

/// Junction diode part of a device with its stored charge.
struct Junction {
    d: DiodeAt,
}

impl Junction {
    /// Forward current (A), its derivative by the forward voltage (S) and the stored charge
    /// (C) at the end of a stage of length `dh` (s) with the charge history `hist` (C): the
    /// implicit stage q = hist + dh·(i − q/τ) solved for q, inserted into i = ((τ + T_M)·i_dc
    /// − q)/T_M.
    fn stage(&self, v: f64, hist: f64, dh: f64) -> (f64, f64, f64) {
        let (i_dc, g_dc) = self.d.static_iv(v);
        match self.d.recovery {
            None => (i_dc, g_dc, 0.0),
            Some(r) => {
                let decay = 1.0 + dh / r.tau;
                let den = r.t_m + dh / decay;
                let i = ((r.tau + r.t_m) * i_dc - hist / decay) / den;
                (i, (r.tau + r.t_m) * g_dc / den, (hist + dh * i) / decay)
            }
        }
    }
}

/// Resolved device: terminal nodes, models at the junction temperature.
struct Dev {
    d: NodeId,
    g: NodeId,
    s: NodeId,
    has_gate: bool,
    channel: Option<Channel>,
    /// Bipolar part of an IGBT.
    bipolar: Option<Bipolar>,
    junction: Option<Junction>,
    c_gs: f64,
    c_gd: Option<Curve>,
    c_ds: Option<Curve>,
}

/// Integrated quantities of a device: charges of C_GS, C_GD, C_DS, stored diode charge and tail
/// charge of an IGBT (C).
type Charges = [f64; N_Q];
const N_Q: usize = 5;
/// Index of the stored diode charge and of the tail charge.
const Q_M: usize = 3;
const Q_T: usize = 4;

/// Device currents (A) at one instant.
#[derive(Clone, Copy, Default)]
struct DevCurrents {
    channel: f64,
    body: f64,
    /// Drain and gate terminal currents.
    d: f64,
    g: f64,
}

/// Linearised device at (v_gs, v_ds): terminal currents and their derivatives.
struct DevStamp {
    i_d: f64,
    i_g: f64,
    /// ∂i_d/∂v_gs, ∂i_d/∂v_ds, ∂i_g/∂v_gs, ∂i_g/∂v_ds in S.
    g: [f64; 4],
    q: Charges,
    cur: DevCurrents,
}

impl Dev {
    fn charges(&self, v_gs: f64, v_ds: f64, q_m: f64, q_t: f64) -> Charges {
        [
            self.c_gs * v_gs,
            self.c_gd.as_ref().map_or(0.0, |c| c.at(v_ds - v_gs).0),
            self.c_ds.as_ref().map_or(0.0, |c| c.at(v_ds).0),
            q_m,
            q_t,
        ]
    }

    /// Terminal currents at the end of a stage: channel, diode and the charge currents
    /// (q(v) − hist)/dh.
    fn stage(&self, v: [f64; 2], hist: &Charges, dh: f64) -> DevStamp {
        let [v_gs, v_ds] = v;
        let (ch, q_t) = match (&self.channel, &self.bipolar) {
            (Some(c), Some(b)) => b.stage(c, v, hist[Q_T], dh),
            (Some(c), None) => (c.current(v_gs, v_ds), 0.0),
            _ => Default::default(),
        };
        let (i_b, g_b, q_m) = match &self.junction {
            Some(j) => j.stage(-v_ds, hist[Q_M], dh),
            None => (0.0, 0.0, 0.0),
        };
        let (q_gd, c_gd) = self.c_gd.as_ref().map_or((0.0, 0.0), |c| c.at(v_ds - v_gs));
        let (q_ds, c_ds) = self.c_ds.as_ref().map_or((0.0, 0.0), |c| c.at(v_ds));
        let q_gs = self.c_gs * v_gs;
        let (i_gs, i_gd, i_ds) = (
            (q_gs - hist[0]) / dh,
            (q_gd - hist[1]) / dh,
            (q_ds - hist[2]) / dh,
        );
        let (a_gs, a_gd, a_ds) = (self.c_gs / dh, c_gd / dh, c_ds / dh);
        let i_d = ch.i - i_b + i_gd + i_ds;
        let i_g = i_gs - i_gd;
        DevStamp {
            i_d,
            i_g,
            g: [
                ch.g_m - a_gd,
                ch.g_ds + g_b + a_gd + a_ds,
                a_gs + a_gd,
                -a_gd,
            ],
            q: [q_gs, q_gd, q_ds, q_m, q_t],
            cur: DevCurrents {
                channel: ch.i,
                body: i_b,
                d: i_d,
                g: i_g,
            },
        }
    }
}

fn row(n: NodeId) -> Option<usize> {
    n.0.checked_sub(1)
}

fn add_a(sys: &mut MnaSystem, r: NodeId, c: NodeId, v: f64) {
    if let (Some(r), Some(c)) = (row(r), row(c)) {
        sys.a.add(r, c, v);
    }
}

fn add_b(sys: &mut MnaSystem, r: NodeId, v: f64) {
    if let Some(r) = row(r) {
        sys.b[r] += v;
    }
}

/// Derivatives of the terminal currents of a device by its port voltages in S, as [`DevStamp::g`].
type Slopes = [f64; 4];

/// Voltages (V) or currents (A) of the ports of every device: gate-source, drain-source.
type Ports = Vec<[f64; 2]>;

/// Factorised matrix A of a stage with the devices linearised at some port voltages, and its
/// response to the port currents.
///
/// Port 2k of device k is the gate-source port, port 2k + 1 the drain-source port. With U the
/// incidence of the port currents (in at the gate or drain, out at the source) and Uᵀ the one of the port
/// voltages, another linearisation has the matrix A + U·ΔG·Uᵀ.
struct Reference {
    lu: Lu,
    /// Linearisation of the devices in A.
    slopes: Vec<Slopes>,
    /// Solution of A·w = u for a unit current into every port; empty for the gate port of a
    /// diode, which does not exist.
    w: Vec<Vec<f64>>,
    /// Port voltage p for a unit current into port q in Ω, Z = Uᵀ·A⁻¹·U, row-major.
    z: Vec<f64>,
}

impl Reference {
    /// Solves (A + U·ΔG·Uᵀ)·x = b − U·j with the devices linearised at `slopes` for the port
    /// voltages of x. `v_b` are the port voltages (V) of A⁻¹·b and `j` port currents (A), both
    /// as [gate-source, drain-source] per device. Returns the port voltages and the port currents y
    /// with x = A⁻¹·(b − U·y) ([`Reference::solution`]), or
    /// `None` when the correction would lose too many digits ([`MAX_CORRECTION`]).
    fn ports(&self, slopes: &[Slopes], v_b: &[[f64; 2]], j: &[[f64; 2]]) -> Option<(Ports, Ports)> {
        let m = self.w.len();
        let change: Vec<Slopes> = slopes
            .iter()
            .zip(&self.slopes)
            .map(|(g, g_0)| std::array::from_fn(|n| g[n] - g_0[n]))
            .collect();
        // (I + Z·ΔG)·v = v_b − Z·j.
        let mut a = vec![0.0; m * m];
        let mut v = v_b.to_vec();
        let mut largest = 0.0f64;
        for (p, (row, z)) in a
            .chunks_exact_mut(m.max(1))
            .zip(self.z.chunks_exact(m.max(1)))
            .enumerate()
        {
            let mut b = v_b[p / 2][p % 2];
            for (k, (d, j)) in change.iter().zip(j).enumerate() {
                // Port currents [i_g, i_d] by the port voltages [v_gs, v_ds].
                let (z_g, z_d) = (z[2 * k], z[2 * k + 1]);
                row[2 * k] = z_g * d[2] + z_d * d[0];
                row[2 * k + 1] = z_g * d[3] + z_d * d[1];
                largest = largest.max(row[2 * k].abs()).max(row[2 * k + 1].abs());
                b -= z_g * j[0] + z_d * j[1];
            }
            row[p] += 1.0;
            v[p / 2][p % 2] = b;
        }
        if largest > MAX_CORRECTION || !eliminate(&mut a, v.as_flattened_mut()) {
            return None;
        }
        let y = change.iter().zip(j).zip(&v);
        let y = y.map(|((d, j), v)| {
            [
                j[0] + d[2] * v[0] + d[3] * v[1],
                j[1] + d[0] * v[0] + d[1] * v[1],
            ]
        });
        let y = y.collect();
        Some((v, y))
    }

    /// x = A⁻¹·(b − U·y) from `x` = A⁻¹·b and the port currents `y` of [`Reference::ports`].
    fn solution(&self, mut x: Vec<f64>, y: &[[f64; 2]]) -> Vec<f64> {
        for (w, i) in self.w.iter().zip(y.as_flattened()) {
            for (x, w) in x.iter_mut().zip(w) {
                *x -= w * i;
            }
        }
        x
    }
}

/// Solves the dense row-major system `a`·x = `b` in place by elimination with partial pivoting;
/// `false` for a matrix that is singular or has a pivot below 1/[`MAX_CORRECTION`] of the largest
/// entry of its row in `a`.
fn eliminate(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    let mut largest: Vec<f64> = a
        .chunks_exact(n.max(1))
        .map(|row| row.iter().fold(0.0, |m, x| x.abs().max(m)))
        .collect();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[p * n + k].abs() {
                p = i;
            }
        }
        let pivot = a[p * n + k];
        if !(pivot.is_finite() && pivot.abs() * MAX_CORRECTION > largest[p]) {
            return false;
        }
        if p != k {
            for c in k..n {
                a.swap(k * n + c, p * n + c);
            }
            b.swap(k, p);
            largest.swap(k, p);
        }
        let (top, below) = a.split_at_mut((k + 1) * n);
        let top = &top[k * n..];
        for (i, row) in below.chunks_exact_mut(n).enumerate() {
            let f = row[k] / pivot;
            if f != 0.0 {
                for (x, t) in row[k + 1..].iter_mut().zip(&top[k + 1..]) {
                    *x -= f * t;
                }
                b[k + 1 + i] -= f * b[k];
            }
        }
    }
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|c| a[k * n + c] * b[c]).sum();
        b[k] = (b[k] - s) / a[k * n + k];
    }
    b.iter().all(|x| x.is_finite())
}

/// `None` instead of [`Error::NonFinite`].
fn finite<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(x) => Ok(Some(x)),
        Err(Error::NonFinite(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Integration state at an accepted time point.
#[derive(Clone)]
struct State {
    /// Per element: x (capacitor voltage in V, inductor current in A) and dx/dt.
    x: Vec<f64>,
    dx: Vec<f64>,
    /// Per device: charges (C) and their derivatives (A), and [v_gs, v_ds] in V.
    q: Vec<Charges>,
    dq: Vec<Charges>,
    v: Vec<[f64; 2]>,
}

/// One solved stage.
struct Stage {
    sol: Vec<f64>,
    st: State,
    cur: Vec<DevCurrents>,
}

struct Engine<'a> {
    dc: &'a DetailedCircuit,
    map: Vec<Option<usize>>,
    devs: Vec<Dev>,
    opts: &'a DetailedOptions,
    sys: MnaSystem,
    /// Running maximum of |x| per reactive element (capacitor voltage in V, inductor current in
    /// A) and of |v_gs|, |v_ds| per device, for the relative tolerance. The voltage of a node
    /// that only inductors connect is no state: it is L·di/dt, whose round-off grows with
    /// 1/h², so it takes part neither in the error control nor in the Newton test.
    scale: Vec<f64>,
    scale_dev: Vec<[f64; 2]>,
    /// Running maximum of the stored diode charge and of the tail charge per device in C.
    scale_q: Vec<[f64; 2]>,
    /// Transformers of the circuit.
    mag: Magnetics,
    /// Newton iterations and factorisations so far (count).
    newton: usize,
    factorizations: usize,
}

impl<'a> Engine<'a> {
    fn new(dc: &'a DetailedCircuit, opts: &'a DetailedOptions) -> Result<Self> {
        let c = &dc.circuit;
        let (map, nb) = layout(c, false);
        let mut devs = Vec::with_capacity(dc.devices.len());
        for d in &dc.devices {
            devs.push(match &d.kind {
                DeviceKind::Mosfet {
                    drain,
                    gate,
                    source,
                    model,
                } => Dev {
                    d: *drain,
                    g: *gate,
                    s: *source,
                    has_gate: true,
                    channel: Some(model.channel(d.t_j)?),
                    bipolar: None,
                    junction: match &model.body {
                        Some(b) => Some(Junction { d: b.at(d.t_j)? }),
                        None => None,
                    },
                    c_gs: model.c_gs,
                    c_gd: Some(Curve::new(&model.c_gd)?),
                    c_ds: Some(Curve::new(&model.c_ds)?),
                },
                DeviceKind::Igbt {
                    collector,
                    gate,
                    emitter,
                    model,
                } => {
                    let (channel, bipolar) = model.at(d.t_j)?;
                    Dev {
                        d: *collector,
                        g: *gate,
                        s: *emitter,
                        has_gate: true,
                        channel: Some(channel),
                        bipolar: Some(bipolar),
                        junction: match &model.diode {
                            Some(b) => Some(Junction { d: b.at(d.t_j)? }),
                            None => None,
                        },
                        c_gs: model.mos.c_gs,
                        c_gd: Some(Curve::new(&model.mos.c_gd)?),
                        c_ds: Some(Curve::new(&model.mos.c_ds)?),
                    }
                }
                DeviceKind::Diode {
                    anode,
                    cathode,
                    model,
                } => Dev {
                    d: *cathode,
                    g: *anode,
                    s: *anode,
                    has_gate: false,
                    channel: None,
                    bipolar: None,
                    junction: Some(Junction {
                        d: model.at(d.t_j)?,
                    }),
                    c_gs: 0.0,
                    c_gd: None,
                    c_ds: model.c_j.as_ref().map(Curve::new).transpose()?,
                },
            });
        }
        // The devices and drivers connect nodes that the linear elements do not.
        let edges: Vec<(NodeId, NodeId)> = devs
            .iter()
            .flat_map(|d| [(d.d, d.s), (d.g, d.s)])
            .chain(dc.drivers.iter().map(|d| (d.out, d.reference)))
            .collect();
        let mag = Magnetics::new(c, &edges);
        Ok(Self {
            dc,
            devs,
            opts,
            sys: MnaSystem::new(c.node_count(), nb),
            scale: vec![0.0; c.elements.len()],
            scale_dev: vec![[0.0; 2]; dc.devices.len()],
            scale_q: vec![[0.0; 2]; dc.devices.len()],
            mag,
            map,
            newton: 0,
            factorizations: 0,
        })
    }

    fn start(&self) -> State {
        let c = &self.dc.circuit;
        let x: Vec<f64> = c
            .elements
            .iter()
            .map(|e| e.initial_state().unwrap_or(0.0))
            .collect();
        let v: Vec<[f64; 2]> = self
            .dc
            .devices
            .iter()
            .map(|d| [d.start.v_gs, d.start.v_ds])
            .collect();
        let q: Vec<Charges> = self
            .devs
            .iter()
            .zip(&self.dc.devices)
            .map(|(dev, d)| {
                let tau = dev
                    .junction
                    .as_ref()
                    .and_then(|j| j.d.recovery)
                    .map_or(0.0, |r| r.tau);
                let q_t = dev.bipolar.map_or(0.0, |b| b.tau * b.kappa * d.start.i_on);
                let q_m = tau * d.start.i_body.max(0.0);
                dev.charges(d.start.v_gs, d.start.v_ds, q_m, q_t)
            })
            .collect();
        State {
            dx: vec![0.0; x.len()],
            dq: vec![[0.0; N_Q]; q.len()],
            x,
            q,
            v,
        }
    }

    /// Tolerance of the state of element `j` (V for a capacitor, A for an inductor).
    fn tol(&self, j: usize) -> f64 {
        let abs = match self.dc.circuit.elements[j].kind {
            ElementKind::Capacitor { .. } => self.opts.abs_tol_v,
            _ => self.opts.abs_tol_i,
        };
        abs + self.opts.rel_tol * self.scale[j]
    }

    fn tol_dev(&self, k: usize, m: usize) -> f64 {
        self.opts.abs_tol_v + self.opts.rel_tol * self.scale_dev[k][m]
    }

    /// Matrix of a stage of length `dh` (s): linear elements plus the devices linearised at
    /// `slopes`.
    fn assemble(&mut self, dh: f64, t: f64, slopes: &[Slopes]) {
        let c = &self.dc.circuit;
        let sys = &mut self.sys;
        sys.a.clear_values();
        for (e, br) in c.elements.iter().zip(&self.map) {
            e.stamp_transient(sys, *br, dh, StepMethod::BackwardEuler);
        }
        self.mag
            .stamp_matrix(sys, &self.map, dh, StepMethod::BackwardEuler);
        for (dev, y) in self.devs.iter().zip(slopes) {
            let (d, g, s) = (dev.d, dev.g, dev.s);
            // i_d enters at the drain, i_g at the gate, both leave at the source (a diode has
            // gate = source = anode and no gate terms).
            for (n, g_gs, g_ds) in [
                (d, y[0], y[1]),
                (g, y[2], y[3]),
                (s, -y[0] - y[2], -y[1] - y[3]),
            ] {
                add_a(sys, n, g, g_gs);
                add_a(sys, n, d, g_ds);
                add_a(sys, n, s, -g_gs - g_ds);
            }
        }
        for drv in &self.dc.drivers {
            let y = 1.0 / drv.resistance(t);
            add_a(sys, drv.out, drv.out, y);
            add_a(sys, drv.reference, drv.reference, y);
            add_a(sys, drv.out, drv.reference, -y);
            add_a(sys, drv.reference, drv.out, -y);
        }
    }

    /// Factorises the matrix of a stage of length `dh` (s) with the devices linearised at `slopes`.
    /// `None` when the response to a port current is not finite.
    fn reference(&mut self, dh: f64, t: f64, slopes: Vec<Slopes>) -> Result<Option<Reference>> {
        self.assemble(dh, t, &slopes);
        self.factorizations += 1;
        let lu = Lu::factor(&mut self.sys.a)?;
        let m = 2 * self.devs.len();
        let mut w = Vec::with_capacity(m);
        for p in 0..m {
            let dev = &self.devs[p / 2];
            let from = if p % 2 == 1 { dev.d } else { dev.g };
            if p % 2 == 0 && !dev.has_gate {
                w.push(Vec::new());
                continue;
            }
            self.sys.b.iter_mut().for_each(|b| *b = 0.0);
            add_b(&mut self.sys, from, 1.0);
            add_b(&mut self.sys, dev.s, -1.0);
            match finite(lu.solve(&self.sys.b))? {
                Some(x) => w.push(x),
                None => return Ok(None),
            }
        }
        let mut z = vec![0.0; m * m];
        for (q, w) in w.iter().enumerate().filter(|(_, w)| !w.is_empty()) {
            for (k, v) in self.port_voltages(w).iter().enumerate() {
                z[2 * k * m + q] = v[0];
                z[(2 * k + 1) * m + q] = v[1];
            }
        }
        Ok(Some(Reference { lu, slopes, w, z }))
    }

    /// [v_gs, v_ds] (V) of every device for the solution `x`.
    fn port_voltages(&self, x: &[f64]) -> Ports {
        self.devs
            .iter()
            .map(|d| [self.sys.voltage(x, d.g, d.s), self.sys.voltage(x, d.d, d.s)])
            .collect()
    }

    /// Solves one implicit stage that ends at `t` (s) with the diagonal step `dh` (s) from the
    /// histories `hx` (elements) and `hq` (devices). `t_side` selects the segment of the
    /// driver resistance. `reference` is the factorised matrix of an earlier stage with the same
    /// `dh` and `t_side`, if there is one; the stage leaves there the one it ended with. Returns the stage and the
    /// linearisation of the devices in its last iteration, `None` when Newton does not converge.
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        t: f64,
        t_side: f64,
        dh: f64,
        hx: &[f64],
        hq: &[Charges],
        guess: &[[f64; 2]],
        reference: &mut Option<Reference>,
    ) -> Result<Option<(Stage, Vec<Slopes>)>> {
        let c = &self.dc.circuit;
        // Right-hand side of the linear elements, the same in every iteration.
        self.sys.b.iter_mut().for_each(|b| *b = 0.0);
        let hist: Vec<History> = hx
            .iter()
            .map(|h| History {
                x: *h,
                ..History::default()
            })
            .collect();
        for ((e, br), h) in c.elements.iter().zip(&self.map).zip(&hist) {
            e.stamp_rhs(&mut self.sys, *br, t, dh, StepMethod::BackwardEuler, h);
        }
        self.mag.stamp_rhs(
            &mut self.sys,
            &self.map,
            dh,
            StepMethod::BackwardEuler,
            |j| &hist[j],
        );
        for drv in &self.dc.drivers {
            let i = drv.voltage(t) / drv.resistance(t_side);
            add_b(&mut self.sys, drv.out, i);
            add_b(&mut self.sys, drv.reference, -i);
        }
        let b = self.sys.b.clone();
        // Solution without the port currents and its port voltages, for the present reference.
        let mut base: Option<(Vec<f64>, Ports)> = None;
        let mut v = guess.to_vec();
        for _ in 0..MAX_NEWTON {
            self.newton += 1;
            let mut slopes = Vec::with_capacity(self.devs.len());
            let mut j = Vec::with_capacity(self.devs.len());
            for ((dev, v), h) in self.devs.iter().zip(&v).zip(hq) {
                let st = dev.stage(*v, h, dh);
                j.push([
                    st.i_g - st.g[2] * v[0] - st.g[3] * v[1],
                    st.i_d - st.g[0] * v[0] - st.g[1] * v[1],
                ]);
                slopes.push(st.g);
            }
            let mut solved = None;
            // An earlier matrix, unless it is too far from this linearisation.
            if let Some(r) = reference.as_ref() {
                if base.is_none() {
                    base = finite(r.lu.solve(&b))?.map(|x| {
                        let v = self.port_voltages(&x);
                        (x, v)
                    });
                }
                solved = base.as_ref().and_then(|(_, v)| r.ports(&slopes, v, &j));
            }
            if solved.is_none() {
                *reference = self.reference(dh, t_side, slopes.clone())?;
                let Some(r) = reference.as_ref() else {
                    return Ok(None);
                };
                let Some(x) = finite(r.lu.solve(&b))? else {
                    return Ok(None);
                };
                let v = self.port_voltages(&x);
                solved = r.ports(&slopes, &v, &j);
                base = Some((x, v));
            }
            let Some((v_new, y)) = solved else {
                return Ok(None);
            };
            // The devices are the only non-linear part: once their voltages stand still, the last
            // linear solution is the solution.
            let converged = v_new.iter().zip(&v).enumerate().all(|(k, (a, b))| {
                (0..2).all(|m| (a[m] - b[m]).abs() <= NEWTON_FRACTION * self.tol_dev(k, m))
            });
            v = v_new;
            if converged {
                let (Some(r), Some((x, _))) = (reference.as_ref(), base) else {
                    return Ok(None);
                };
                let x = r.solution(x, &y);
                return Ok(Some((self.finish(x, v, dh, hx, hq), slopes)));
            }
        }
        Ok(None)
    }

    /// State and device currents of a converged stage.
    fn finish(
        &self,
        sol: Vec<f64>,
        v: Vec<[f64; 2]>,
        dh: f64,
        hx: &[f64],
        hq: &[Charges],
    ) -> Stage {
        let c = &self.dc.circuit;
        let (mut x, mut dx) = (vec![0.0; hx.len()], vec![0.0; hx.len()]);
        for (j, (e, br)) in c.elements.iter().zip(&self.map).enumerate() {
            x[j] = match (&e.kind, br) {
                (ElementKind::Capacitor { .. }, _) => self.sys.voltage(&sol, e.a, e.b),
                (
                    ElementKind::Inductor { .. }
                    | ElementKind::Transformer { .. }
                    | ElementKind::Winding { .. },
                    Some(br),
                ) => sol[self.sys.branch_row(*br)],
                _ => continue,
            };
            dx[j] = (x[j] - hx[j]) / dh;
        }
        let mut q = Vec::with_capacity(hq.len());
        let mut dq = Vec::with_capacity(hq.len());
        let mut cur = Vec::with_capacity(hq.len());
        for ((dev, v), h) in self.devs.iter().zip(&v).zip(hq) {
            let st = dev.stage(*v, h, dh);
            let mut d = [0.0; N_Q];
            for m in 0..N_Q {
                d[m] = (st.q[m] - h[m]) / dh;
            }
            q.push(st.q);
            dq.push(d);
            cur.push(st.cur);
        }
        Stage {
            sol,
            st: State { x, dx, q, dq, v },
            cur,
        }
    }

    /// Largest ratio of the filtered local error of the states to its tolerance. `ex` and `eq` are the
    /// errors of the integrated quantities, `v` the device voltages; the solve with the stage matrix (the
    /// devices linearised at `slopes`) turns them into
    /// errors of the node voltages and branch currents and damps the stiff ones (Hosea &
    /// Shampine 1996, sec. 5; Hairer & Wanner, *Solving ODEs II*, §IV.8).
    fn error_ratio(
        &mut self,
        reference: &Reference,
        slopes: &[Slopes],
        dh: f64,
        ex: &[f64],
        eq: &[Charges],
        v: &[[f64; 2]],
    ) -> Result<f64> {
        let c = &self.dc.circuit;
        self.sys.b.iter_mut().for_each(|b| *b = 0.0);
        for ((e, br), err) in c.elements.iter().zip(&self.map).zip(ex) {
            match (&e.kind, br) {
                (ElementKind::Capacitor { c, .. }, _) => {
                    add_b(&mut self.sys, e.a, c * err / dh);
                    add_b(&mut self.sys, e.b, -c * err / dh);
                }
                (ElementKind::Inductor { l, .. }, Some(br)) => {
                    self.sys.branch_rhs(*br, -l * err / dh)
                }
                _ => {}
            }
        }
        for g in &self.mag.groups {
            for (k, &ek) in g.elements.iter().enumerate() {
                let y: f64 = g
                    .elements
                    .iter()
                    .enumerate()
                    .map(|(j, &ej)| g.l(k, j) * ex[ej])
                    .sum();
                if let Some(br) = self.map[ek] {
                    self.sys.branch_rhs(br, -y / dh);
                }
            }
        }
        for ((dev, e), v) in self.devs.iter().zip(eq).zip(v) {
            let i_m = match dev.junction.as_ref().and_then(|j| j.d.recovery) {
                Some(r) => e[Q_M] / (r.t_m * (1.0 + dh / r.tau) + dh),
                None => 0.0,
            };
            let i_t = dev
                .bipolar
                .map_or(0.0, |b| e[Q_T] * b.tail(v[1]).0 / (b.tau + dh));
            let j_d = (e[1] + e[2]) / dh - i_m - i_t;
            let j_g = (e[0] - e[1]) / dh;
            add_b(&mut self.sys, dev.d, j_d);
            if dev.has_gate {
                add_b(&mut self.sys, dev.g, j_g);
                add_b(&mut self.sys, dev.s, -j_d - j_g);
            } else {
                add_b(&mut self.sys, dev.s, -j_d);
            }
        }
        let Some(x) = finite(reference.lu.solve(&self.sys.b))? else {
            return Ok(f64::INFINITY);
        };
        let none = vec![[0.0; 2]; slopes.len()];
        let Some((v_e, y)) = reference.ports(slopes, &self.port_voltages(&x), &none) else {
            return Ok(f64::INFINITY);
        };
        let e = reference.solution(x, &y);
        let mut r: f64 = 0.0;
        // The stored charge is a state of its own: with a voltage across the diode that the
        // circuit imposes, no other error shows it.
        for ((dev, e), scale) in self.devs.iter().zip(eq).zip(&self.scale_q) {
            if let Some(rec) = dev.junction.as_ref().and_then(|j| j.d.recovery) {
                let tol = self.opts.abs_tol_i * rec.tau + self.opts.rel_tol * scale[0];
                r = r.max(e[Q_M].abs() / tol);
            }
            if let Some(b) = &dev.bipolar {
                let tol = self.opts.abs_tol_i * b.tau + self.opts.rel_tol * scale[1];
                r = r.max(e[Q_T].abs() / tol);
            }
        }
        for (j, (el, br)) in c.elements.iter().zip(&self.map).enumerate() {
            let err = match (&el.kind, br) {
                (ElementKind::Capacitor { .. }, _) => self.sys.voltage(&e, el.a, el.b),
                (
                    ElementKind::Inductor { .. }
                    | ElementKind::Transformer { .. }
                    | ElementKind::Winding { .. },
                    Some(br),
                ) => e[self.sys.branch_row(*br)],
                _ => continue,
            };
            r = r.max(err.abs() / self.tol(j));
        }
        for (k, d) in self.devs.iter().enumerate() {
            // A diode without junction capacitance has no voltage state.
            if d.c_ds.is_none() {
                continue;
            }
            for (m, v) in v_e[k].iter().enumerate() {
                r = r.max(v.abs() / self.tol_dev(k, m));
            }
        }
        Ok(r)
    }

    fn update_scale(&mut self, s: &Stage) {
        for (m, x) in self.scale.iter_mut().zip(&s.st.x) {
            *m = m.max(x.abs());
        }
        for (m, v) in self.scale_dev.iter_mut().zip(&s.st.v) {
            for k in 0..2 {
                m[k] = m[k].max(v[k].abs());
            }
        }
        for (m, q) in self.scale_q.iter_mut().zip(&s.st.q) {
            m[0] = m[0].max(q[Q_M].abs());
            m[1] = m[1].max(q[Q_T].abs());
        }
    }

    /// One step from `st` at `t0` with length `h`. `restart`: the derivatives of `st` are not
    /// valid (start, kink of a source), use the two-stage SDIRK method, which does not read
    /// them. Returns the stages of the step (their weights in [`stage_weights`]) and the error
    /// ratio, or `None` when Newton failed.
    fn step(
        &mut self,
        t0: f64,
        t1: f64,
        st: &State,
        restart: bool,
    ) -> Result<Option<(Stage, Stage, f64)>> {
        let h = t1 - t0;
        let dh = D * h;
        // The driver resistance is constant between breakpoints; read it inside the step.
        let mid = t0 + 0.5 * h;
        let hist = |a: &[(&State, f64)]| -> (Vec<f64>, Vec<Charges>) {
            let mut x = st.x.clone();
            let mut q = st.q.clone();
            for (s, w) in a {
                for (x, d) in x.iter_mut().zip(&s.dx) {
                    *x += h * w * d;
                }
                for (q, d) in q.iter_mut().zip(&s.dq) {
                    for m in 0..N_Q {
                        q[m] += h * w * d[m];
                    }
                }
            }
            (x, q)
        };
        let (c1, a1) = if restart { (D, 0.0) } else { (2.0 * D, D) };
        let (hx, hq) = hist(&[(st, a1)]);
        // Both stages have the same length, so they share the factorised matrix.
        let mut lu = None;
        let Some((s1, _)) = self.stage(t0 + c1 * h, mid, dh, &hx, &hq, &st.v, &mut lu)? else {
            return Ok(None);
        };
        let (hx, hq) = if restart {
            hist(&[(&s1.st, 1.0 - D)])
        } else {
            hist(&[(st, W), (&s1.st, W)])
        };
        let Some((s2, slopes)) = self.stage(t1, mid, dh, &hx, &hq, &s1.st.v, &mut lu)? else {
            return Ok(None);
        };
        let Some(lu) = lu else { return Ok(None) };
        // Differences b − b̂ of the solution and the embedded one.
        let (e0, e1, e2) = if restart {
            (0.0, -D, D) // embedded: first order, b̂ = (1, 0)
        } else {
            // Embedded third order: b̂ = ((1 − w)/3, (3w + 1)/3, d/3) (Hosea & Shampine 1996).
            (
                W - (1.0 - W) / 3.0,
                W - (3.0 * W + 1.0) / 3.0,
                2.0 * D / 3.0,
            )
        };
        let ex: Vec<f64> = (0..st.x.len())
            .map(|j| h * (e0 * st.dx[j] + e1 * s1.st.dx[j] + e2 * s2.st.dx[j]))
            .collect();
        let eq: Vec<Charges> = (0..st.q.len())
            .map(|k| {
                std::array::from_fn(|m| {
                    h * (e0 * st.dq[k][m] + e1 * s1.st.dq[k][m] + e2 * s2.st.dq[k][m])
                })
            })
            .collect();
        self.update_scale(&s2);
        let r = self.error_ratio(&lu, &slopes, dh, &ex, &eq, &s2.st.v)?;
        Ok(Some((s1, s2, r)))
    }

    /// Currents (A) of all circuit elements at a stage that ends at `t` (s).
    fn element_currents(&self, s: &Stage, t: f64) -> Vec<f64> {
        let c = &self.dc.circuit;
        c.elements
            .iter()
            .zip(&self.map)
            .enumerate()
            .map(|(j, (e, br))| match (&e.kind, br) {
                (_, Some(br)) => s.sol[self.sys.branch_row(*br)],
                (ElementKind::Resistor { r }, _) => self.sys.voltage(&s.sol, e.a, e.b) / r,
                (ElementKind::Capacitor { c, .. }, _) => c * s.st.dx[j],
                (ElementKind::CurrentSource(w), _) => w.value(t),
                (ElementKind::Vccs { gm, control }, _) => {
                    gm * self.sys.voltage(&s.sol, control[0], control[1])
                }
                _ => 0.0,
            })
            .collect()
    }
}

/// Power (W) that a device absorbs at its drain-source terminals and that it turns into heat.
fn powers(v: &[f64; 2], i: &DevCurrents) -> [f64; 2] {
    [v[1] * i.d, v[1] * (i.channel - i.body)]
}

struct Recorder {
    res: DetailedResult,
    energy: Vec<[f64; 2]>,
}

impl Recorder {
    fn clear(&mut self) {
        let r = &mut self.res;
        r.times.clear();
        let waves = r.node_voltages.iter_mut().chain(&mut r.element_currents);
        waves.for_each(Vec::clear);
        for d in &mut r.devices {
            *d = DeviceTrace::named(&d.name);
        }
    }

    fn push(&mut self, eng: &Engine<'_>, t: f64, s: &Stage) {
        let r = &mut self.res;
        r.times.push(t);
        for (w, v) in r.node_voltages.iter_mut().zip(&s.sol) {
            w.push(*v);
        }
        for (w, i) in r
            .element_currents
            .iter_mut()
            .zip(eng.element_currents(s, t))
        {
            w.push(i);
        }
        for (((d, v), i), e) in r
            .devices
            .iter_mut()
            .zip(&s.st.v)
            .zip(&s.cur)
            .zip(&self.energy)
        {
            d.v_gs.push(v[0]);
            d.v_ds.push(v[1]);
            d.i_d.push(i.d);
            d.i_g.push(i.g);
            d.i_channel.push(i.channel);
            d.i_body.push(i.body);
            d.e_terminal.push(e[0]);
            d.e_heat.push(e[1]);
        }
    }
}

/// Instants inside (t_start, t_stop) at which a source or a driver has a kink, sorted.
fn breakpoints(dc: &DetailedCircuit, t_start: f64, t_stop: f64) -> Result<Vec<f64>> {
    let mut t: Vec<f64> = Vec::new();
    for e in &dc.circuit.elements {
        if let ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) = &e.kind {
            let jump = w.next_jump(t_start);
            if jump < t_stop {
                return Err(Error::InvalidParameter(format!(
                    "{}: the source jumps at t = {jump} s; the detailed transient needs finite \
                     edges (a piecewise-linear source)",
                    e.name
                )));
            }
            if let Waveform::Pwl { points } = w {
                t.extend(points.iter().map(|p| p.0));
            }
        }
    }
    for d in &dc.drivers {
        t.extend(d.points().iter().map(|p| p.0));
    }
    t.retain(|&x| x > t_start && x < t_stop);
    t.push(t_stop);
    t.sort_by(f64::total_cmp);
    // Kinks closer than the time resolution are one breakpoint.
    let eps = 1e-9 * (t_stop - t_start);
    t.dedup_by(|b, a| *b - *a <= eps);
    if let Some(l) = t.last_mut() {
        *l = t_stop;
    }
    Ok(t)
}

/// Receives the points of a run in pieces of about [`PIECE`] points.
type Sink<'a> = &'a mut dyn FnMut(&DetailedResult) -> Result<()>;

/// Points of a piece (count).
const PIECE: usize = 4096;

/// The run of `dc`. With a `sink` the points go there in pieces and the result holds none; the energies
/// of the devices count from the start of the run in every piece.
pub(super) fn run(
    dc: &DetailedCircuit,
    opts: &DetailedOptions,
    observer: &mut dyn FnMut(Progress) -> Control,
    mut sink: Option<Sink<'_>>,
) -> Result<DetailedResult> {
    dc.validate()?;
    dc.circuit.reject_nonlinear()?;
    opts.validate()?;
    let c = &dc.circuit;
    // The gates start at the level of `start_on`: an earlier edge would contradict it.
    if let Some(t) = dc
        .drivers
        .iter()
        .filter_map(|d| d.edges.first())
        .map(|e| e.0)
        .find(|&t| t < opts.t_start)
    {
        return Err(Error::InvalidParameter(format!(
            "gate edge at {t} s lies before the start of the run at {} s",
            opts.t_start
        )));
    }
    let ends = breakpoints(dc, opts.t_start, opts.t_stop)?;
    let mut eng = Engine::new(dc, opts)?;
    let mut st = eng.start();
    let mut rec = Recorder {
        res: DetailedResult {
            times: Vec::new(),
            nodes: c.nodes.clone(),
            elements: c.elements.iter().map(|e| e.name.clone()).collect(),
            node_voltages: vec![Vec::new(); c.node_count()],
            element_currents: vec![Vec::new(); c.elements.len()],
            devices: dc
                .devices
                .iter()
                .map(|d| DeviceTrace::named(&d.name))
                .collect(),
            steps_accepted: 0,
            steps_rejected: 0,
            newton_iterations: 0,
        },
        energy: vec![[0.0; 2]; dc.devices.len()],
    };
    let mut power = vec![[0.0; 2]; dc.devices.len()];
    let mut t = opts.t_start;
    let mut h_last = f64::INFINITY;
    for t_end in ends {
        let mut restart = true;
        let mut h = h_last
            .min(RESTART_FRACTION * (t_end - t))
            .clamp(opts.h_min, opts.h_max);
        while t < t_end {
            if rec.res.steps_accepted + rec.res.steps_rejected >= opts.max_steps {
                return Err(Error::InvalidParameter(format!(
                    "detailed run: {} steps reach only t = {t} s of [{}, {}] s; simulate a \
                     shorter time or raise max_steps",
                    opts.max_steps, opts.t_start, opts.t_stop
                )));
            }
            // A step that would leave a sliver before the breakpoint is stretched or halved.
            let left = t_end - t;
            let t1 = if h >= 0.999 * left {
                t_end
            } else if h > 0.5 * left {
                t + 0.5 * left
            } else {
                t + h
            };
            let taken = t1 - t;
            let out = eng.step(t, t1, &st, restart)?;
            let order = if restart { 2.0 } else { 3.0 };
            let (s1, s2, r) = match out {
                Some((s1, s2, r)) if r <= 1.0 => (s1, s2, r),
                other => {
                    rec.res.steps_rejected += 1;
                    let fac = match other {
                        Some((_, _, r)) if r.is_finite() => {
                            (0.9 * r.powf(-1.0 / order)).clamp(0.1, 0.8)
                        }
                        _ => 0.1,
                    };
                    h = taken * fac;
                    if h < opts.h_min {
                        return Err(Error::StepTooSmall { t, h });
                    }
                    continue;
                }
            };
            if rec.res.steps_accepted == 0 {
                // The start point: the first solved stage lies D·h after it, h being 1e-4 of the
                // first interval or less.
                rec.push(&eng, t, &s1);
                for (p, (v, i)) in power.iter_mut().zip(s1.st.v.iter().zip(&s1.cur)) {
                    *p = powers(v, i);
                }
            }
            for (k, e) in rec.energy.iter_mut().enumerate() {
                let p1 = powers(&s1.st.v[k], &s1.cur[k]);
                let p2 = powers(&s2.st.v[k], &s2.cur[k]);
                for m in 0..2 {
                    e[m] += taken
                        * if restart {
                            (1.0 - D) * p1[m] + D * p2[m]
                        } else {
                            W * (power[k][m] + p1[m]) + D * p2[m]
                        };
                }
                power[k] = p2;
            }
            t = t1;
            rec.push(&eng, t, &s2);
            rec.res.steps_accepted += 1;
            if let Some(sink) = sink.as_mut().filter(|_| rec.res.times.len() >= PIECE) {
                sink(&rec.res)?;
                rec.clear();
            }
            st = s2.st;
            restart = false;
            let grow = if r > 0.0 {
                (0.9 * r.powf(-1.0 / order)).clamp(0.2, MAX_GROWTH)
            } else {
                MAX_GROWTH
            };
            h = (taken * grow).clamp(opts.h_min, opts.h_max);
            h_last = h;
            let p = Progress {
                t,
                t_simulated: t - opts.t_start,
                steps_accepted: rec.res.steps_accepted,
                period: 0,
                shooting_iteration: 0,
            };
            if observer(p) == Control::Stop {
                return Err(Error::Cancelled);
            }
        }
    }
    rec.res.newton_iterations = eng.newton;
    if let Some(sink) = sink {
        sink(&rec.res)?;
        rec.clear();
    }
    Ok(rec.res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::detailed::{
        DeviceStart, DiodeModel, GateDrive, GateSignal, MosfetModel, Package,
    };
    use crate::circuit::Circuit;

    #[test]
    fn elimination_with_row_exchange() {
        // [0 2; 4 1]·[1; 3] = [6; 7]: the first pivot is zero without an exchange.
        let mut b = [6.0, 7.0];
        assert!(eliminate(&mut [0.0, 2.0, 4.0, 1.0], &mut b));
        assert_eq!(b, [1.0, 3.0]);
        assert!(!eliminate(&mut [1.0, 2.0, 2.0, 4.0], &mut [1.0, 1.0]));
        assert!(!eliminate(&mut [f64::NAN], &mut [1.0]));
        // Second pivot 1e-9 of its row: rounding errors would decide the solution.
        let mut a = [1.0, 1.0, 1.0, 1.0 + 1e-9];
        assert!(!eliminate(&mut a, &mut [1.0, 1.0]));
        assert!(eliminate(&mut [], &mut []));
    }

    /// A MOSFET (chip node 0) to ground and a diode to a 400 V bus at an inductive node, all
    /// states at zero except 10 A in the inductor.
    fn switching_cell(gate: &GateSignal) -> DetailedCircuit {
        let mut c = Circuit::new();
        let (bus, sw) = (c.add_node("bus"), c.add_node("sw"));
        c.voltage_source("v", bus, NodeId::GROUND, Waveform::Dc { value: 400.0 });
        c.inductor("l", bus, sw, 100e-6, 10.0);
        c.capacitor("c", sw, NodeId::GROUND, 50e-12, 0.0);
        let mut dc = DetailedCircuit::new(c);
        let curve = CapacitanceCurve::constant(100e-12);
        let diode = DiodeModel {
            v_f0: 1.0,
            v_f0_tc: 0.0,
            r_f: 0.02,
            r_f_tc: 0.0,
            v_smooth: 0.05,
            c_j: Some(curve.clone()),
            recovery: None,
        };
        let mosfet = MosfetModel {
            v_th: 4.0,
            v_th_tc: 0.0,
            k: 6.0,
            alpha: 1.6,
            mobility_exp: 0.0,
            lambda: 0.0,
            dibl: 0.0,
            v_smooth: 0.2,
            v_gs_on: 15.0,
            r_ds_on_25: 0.04,
            r_ds_on_tc: 0.0,
            c_gs: 2e-9,
            c_gd: curve.clone(),
            c_ds: curve,
            r_g_int: 2.0,
            body: Some(diode.clone()),
        };
        let package = Package {
            l_d: 3e-9,
            l_s: 5e-9,
            l_g: 4e-9,
            kelvin_source: true,
        };
        let drive = GateDrive {
            v_on: 15.0,
            v_off: 0.0,
            r_g_on: 5.0,
            r_g_off: 5.0,
            t_edge: 5e-9,
        };
        let start = DeviceStart::default();
        dc.mosfet(
            "q",
            sw,
            NodeId::GROUND,
            &mosfet,
            &package,
            &drive,
            gate,
            25.0,
            start,
        )
        .unwrap();
        dc.diode("d", sw, bus, &diode, 25.0, start).unwrap();
        dc
    }

    /// The correction of the factorised matrix gives the solution of a factorisation with the new
    /// linearisation, with slopes from blocking to fully on.
    #[test]
    fn port_correction_equals_a_new_factorisation() {
        let dc = switching_cell(&GateSignal::constant(true));
        let opts = DetailedOptions::new(0.0, 1e-6);
        let mut eng = Engine::new(&dc, &opts).unwrap();
        let dh = 1e-9;
        let slopes = |v: [[f64; 2]; 2]| -> Vec<Slopes> {
            let stamp = |(d, v): (&Dev, [f64; 2])| d.stage(v, &[0.0; N_Q], dh).g;
            eng.devs.iter().zip(v).map(stamp).collect()
        };
        let off = slopes([[0.0, 400.0], [0.0, 5.0]]);
        let on = slopes([[15.0, 0.4], [0.0, -1.3]]);
        // The channel in its ohmic range conducts about 1/r_ds_on = 25 S more.
        assert!(on[0][1] - off[0][1] > 10.0, "{on:?} {off:?}");
        let j = vec![[0.3, -7.0], [0.0, 4.0]];
        for (from, to) in [(&off, &on), (&on, &off), (&on, &on)] {
            let r = eng.reference(dh, 0.0, from.clone()).unwrap().unwrap();
            let n = eng.sys.b.len();
            let b: Vec<f64> = (0..n).map(|k| 1.0 + k as f64).collect();
            let x_b = r.lu.solve(&b).unwrap();
            let (v, y) = r.ports(to, &eng.port_voltages(&x_b), &j).unwrap();
            let x = r.solution(x_b, &y);

            eng.assemble(dh, 0.0, to);
            eng.sys.b.copy_from_slice(&b);
            for (dev, [j_g, j_d]) in eng.devs.iter().zip(&j) {
                add_b(&mut eng.sys, dev.g, -j_g);
                add_b(&mut eng.sys, dev.d, -j_d);
                add_b(&mut eng.sys, dev.s, j_g + j_d);
            }
            let want = Lu::factor(&mut eng.sys.a)
                .unwrap()
                .solve(&eng.sys.b)
                .unwrap();
            let largest = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            for (got, want) in x.iter().zip(&want) {
                assert!((got - want).abs() <= 1e-10 * largest, "{got} {want}");
            }
            for (got, want) in v
                .iter()
                .flatten()
                .zip(eng.port_voltages(&want).iter().flatten())
            {
                assert!((got - want).abs() <= 1e-10 * largest, "{got} {want}");
            }
        }
    }

    /// Guard against speed regressions: a step costs one factorisation, also while the MOSFET
    /// switches and the diode takes over, although it takes several Newton iterations.
    #[test]
    fn one_factorisation_per_step() {
        let dc = switching_cell(&GateSignal {
            start_on: true,
            edges: vec![(100e-9, false)],
        });
        let opts = DetailedOptions::new(0.0, 400e-9);
        let mut eng = Engine::new(&dc, &opts).unwrap();
        let mut st = eng.start();
        let h = 0.5e-9;
        for k in 0..800 {
            let t = k as f64 * h;
            let restart = k == 0 || k == 200 || k == 210; // start and the ends of the gate ramp
            let (_, s2, _) = eng.step(t, t + h, &st, restart).unwrap().unwrap();
            st = s2.st;
        }
        // The current went from the MOSFET into the diode.
        assert!(st.v[0][1] > 395.0, "{:?}", st.v);
        assert!(eng.newton >= 2 * 1600, "{} iterations", eng.newton);
        assert!(
            eng.factorizations <= 840,
            "{} factorisations",
            eng.factorizations
        );
    }
}
