//! Conducted emission (EMC) of a converter in periodic steady state, 150 kHz to 30 MHz.
//!
//! - [`harmonics`]: amplitude and phase of the harmonics of any piecewise-linear signal.
//! - [`ArtificialNetwork`]: the artificial network (LISN) between supply and converter, at
//!   which the disturbance voltage is measured.
//! - [`Disturbance`]: disturbance voltage of both lines in dBµV, with its common-mode and
//!   differential-mode parts.
//! - [`LimitLine`]: a limit over frequency and the margin of a spectrum to it.
//! - [`CommonModeChoke`]: impedance, flux density and losses of a common-mode choke with a
//!   frequency-dependent permeability.
//! - [`insertion_loss`], [`output_impedance`]: the filter as a linear network.
//! - [`design_filter`]: start values of a filter from the missing attenuation.
//! - [`conducted_emission`]: the calculation for a [`crate::circuit::Circuit`], with ideal or
//!   with real switching edges.
//!
//! **What the line spectrum stands for.** A measuring receiver has a bandwidth of 9 kHz between
//! 150 kHz and 30 MHz (CISPR 16-1-1, band B). A converter with a constant switching frequency
//! has spectral lines at multiples of it. As long as only one line lies within the bandwidth,
//! the receiver sees a sine of constant amplitude, and its peak, quasi-peak and average
//! detectors all read the RMS value of that sine. The levels here are these RMS values, and they
//! can be compared with a quasi-peak and with an average limit. For a fundamental below
//! [`F_0_MIN`], e.g. a sine-PWM inverter whose spectrum repeats with the output frequency,
//! several lines fall into the bandwidth and the detectors differ. That needs a receiver model,
//! which does not exist here; the calculation refuses such a case.
//!
//! **What the result does not contain:** everything that is not in the circuit, such as coupling
//! through fields, the inductance of the wiring and the parasitics of the parts. Above some
//! 10 MHz these decide. The result is an aid for the design and no proof that a standard is met.

mod choke;
mod design;
mod emission;
mod filter;
mod linear;
mod network;
mod run;
mod spectrum;

pub use choke::{
    check_permeability, permeability_at, ChokeLosses, ChokeNetwork, CommonModeChoke,
    PermeabilityPoint, PERMEABILITY_F,
};
pub use design::{
    corner_frequency, damping_branch, design_filter, required_attenuation, y_capacitance_limit,
    AttenuationPoint, DampingBranch, FilterTargets, FilterValues,
};
pub use emission::{dbuv, Disturbance, LimitLine, LimitPoint, Margin, Trace, LEVEL_FLOOR};
pub use filter::{
    insertion_loss, output_impedance, FilterPorts, FilterTerminations, InsertionLoss,
    OutputImpedance, Resonance, SeriesImpedance,
};
pub use network::{ArtificialNetwork, NetworkPort};
pub use run::{
    conducted_emission, conducted_emission_with, DeviceLoss, EdgeModel, ElementCurrent,
    EmissionDetail, EmissionExtras, EmissionOptions, EmissionRun, MeasuringPorts, RealEdges,
    StrayInductance, POINTS_PER_CYCLE, REPEAT_LEVEL,
};
pub use spectrum::{harmonics, Harmonics};

/// Lower end of the frequency range in Hz (band B of CISPR 16-1-1).
pub const F_MIN: f64 = 150e3;

/// Upper end of the frequency range in Hz (band B of CISPR 16-1-1). Above it the bandwidth of the
/// receiver and the measurement change.
pub const F_MAX: f64 = 30e6;

/// Smallest fundamental frequency in Hz for which a line spectrum is comparable with a receiver
/// reading: the 6 dB bandwidth of the receiver in band B, 9 kHz (CISPR 16-1-1).
///
/// At this spacing a neighbour line of the same amplitude is 24 dB down in a filter of Gaussian
/// shape (6 dB · (9 kHz / 4.5 kHz)²), so that two of them change the peak value by at most
/// 20·lg(1 + 2·10^(−24/20)) = 1.0 dB. Next to a stronger neighbour the reading rises more (20 dB
/// stronger: about 7 dB), but there the neighbour has the smaller margin. At 20 kHz the effect is
/// gone.
pub const F_0_MIN: f64 = 9e3;
