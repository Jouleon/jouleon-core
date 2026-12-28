//! # jouleon-core
//!
//! The physics core of Jouleon. It has no I/O and no UI dependencies, so it compiles
//! for every target (desktop, Android, iOS, WebAssembly).
//!
//! Phase 0 contents:
//! - [`circuit`]: electrical netlists with modified nodal analysis (MNA), DC operating point
//!   and fixed-step transient analysis (trapezoidal / BDF2); switched circuits, periodic
//!   steady state (Newton shooting) and converter templates (simulation mode 3); real switching
//!   edges with non-linear devices ([`circuit::detailed`]).
//! - [`network`]: a small linear network solver based on nodal analysis. It is used for
//!   thermal networks today and is the seed of the MNA solver for electrical circuits.
//! - [`thermal`]: Foster and Cauer thermal models (Z_th, Foster ↔ Cauer conversion) and
//!   steady-state thermal networks (several devices on a shared heat sink), and transient
//!   integration of Foster chains, Cauer ladders and RC networks.
//! - [`losses`]: conduction and switching loss models for MOSFETs and IGBTs, and inductor
//!   losses (iGSE core loss, winding loss with R_ac(f) and Dowell).
//! - [`mission`]: mission (load) profiles, thermal long-term simulation with per-step
//!   loss–temperature exchange and rainflow counting of T_j(t) (simulation mode 4).
//! - [`topology`]: analytic operating-point calculations (buck converter).
//! - [`optimize`]: grid sweeps, Pareto fronts and bounded minimisation (golden section, Brent,
//!   Nelder–Mead, integer enumeration) over caller-supplied objective closures.
//! - [`measurement`]: measurement-chain blocks (sensor with pole, noise and clamping; converter
//!   with sinc filter, decimation and quantisation): what a controller sees of a signal.
//! - [`passives`]: inductances and capacitances from model parameters (core and gap, A_L,
//!   plate and multilayer capacitors, DC-bias derating, ESR, conductor parasitics, resonant
//!   tanks), either given or computed ([`passives::InductanceInput`]).
//! - [`emc`]: conducted emission from 150 kHz to 30 MHz: harmonics of a signal, artificial
//!   networks (LISN), disturbance voltage in dBµV, measuring receiver, limit lines.
//! - [`power`]: harmonics and distortion (THD) of a signal, active, reactive and apparent power,
//!   power factor.
//! - [`mains`]: harmonic currents at the public mains against a table of limits.
//! - [`coupling`]: electro-thermal fixed-point iteration (losses ↔ junction temperature),
//!   for one device or several devices in one thermal network.
//!
//! All values are SI units (V, A, W, Ω, J, s, K/W) and temperatures are in °C.

pub mod circuit;
pub mod coupling;
pub mod emc;
pub mod losses;
pub mod mains;
pub mod measurement;
pub mod mission;
pub mod network;
pub mod optimize;
pub mod passives;
pub mod power;
pub mod thermal;
pub mod topology;

/// Errors from the core.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The system matrix is singular (e.g. a floating node without a path to ground).
    SingularMatrix,
    /// A parameter is outside its valid range.
    InvalidParameter(String),
    /// An iteration did not converge.
    NoConvergence { iterations: usize },
    /// Electro-thermal thermal runaway: the junction temperature of `device` (index in the
    /// caller's device list) rose above the runaway limit; `t_j` is that iterate in °C.
    ThermalRunaway { device: usize, t_j: f64 },
    /// A computed or assembled value is NaN or infinite; the string names the quantity.
    NonFinite(String),
    /// Adaptive time stepping needed a step below the allowed minimum: at time `t` (s) the
    /// local truncation error asked for a step `h` (s) smaller than `h_min`.
    StepTooSmall { t: f64, h: f64 },
    /// The caller's progress observer asked to stop (e.g. a cancel button); no result.
    Cancelled,
    /// The requested model exists in the API but is not implemented yet (e.g. a converter
    /// template whose topology task is still open); the string names the model.
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::SingularMatrix => write!(f, "singular system matrix (floating node?)"),
            Error::InvalidParameter(p) => write!(f, "invalid parameter: {p}"),
            Error::NoConvergence { iterations } => {
                write!(f, "no convergence after {iterations} iterations")
            }
            Error::ThermalRunaway { device, t_j } => write!(
                f,
                "thermal runaway: junction temperature of device {device} reached {t_j} °C"
            ),
            Error::NonFinite(q) => write!(f, "non-finite value: {q}"),
            Error::StepTooSmall { t, h } => write!(
                f,
                "time step too small: at t = {t} s the error control asked for h = {h} s, below h_min"
            ),
            Error::Cancelled => write!(f, "cancelled by the caller"),
            Error::Unsupported(m) => write!(f, "not implemented yet: {m}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
