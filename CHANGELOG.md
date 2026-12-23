# Changelog

All notable changes to `jouleon-core` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.2.0] - 2026-12-23

### Added

- Closed loop: `Circuit::switching_transient_controlled` runs the switching transient with a
  sampled controller. The caller's `Controller` (a trait, or any closure) reads voltages and
  currents at the sampling instants of a `ControlLoop` and sets duty cycles, which the gates take
  over at the start of a carrier period after the computation delay. `ControlledResult` holds the
  waveforms and the trace of samples and duties (module `circuit::control`). Runs without a
  controller are unchanged.

## [3.1.0] - 2026-12-20

### Added

- Module `passives` (jouleon/jouleon-core#4): inductances and capacitances from model
  parameters instead of hand-calculated values. `MagneticPath` (reluctance model with fringing,
  A_L, turns and gap for a target L, L(i) with the permeability roll-off), `inductance_from_al`,
  `turns_from_al`, `magnetizing_inductance`; `PlateCapacitor` (plate and MLCC),
  `DcBiasDerating` (class-2 DC bias, small-signal and charge-equivalent C),
  `esr_from_dissipation_factor`; round wire, wire pair, coax and microstrip (`Microstrip`)
  inductance and capacitance; resonant tanks `SeriesTank`, `LlcTank`, `CllcTank` and
  `fha_ac_resistance`. `InductanceInput` / `CapacitanceInput` take a value, model parameters or
  both (a given value wins) and `resolve()` reports the source.
- Module `topology::filter`: `output_capacitance` / `output_voltage_ripple` for buck, boost,
  push-pull, full bridge and flyback (exact charge of the piecewise-linear current),
  `with_output_inductance` for push-pull and full bridge, flyback
  `magnetizing_inductance_for_ripple` and `critical_magnetizing_inductance`, and
  `from_ripple_or_inductance_input` for buck and boost.
- `TransformerDesign::magnetizing_inductance` (the designer's L_m without a full evaluation).

## [3.0.0] - 2026-12-19

### Changed

- Moved out of the Jouleon monorepo into its own repository `jouleon/jouleon-core`, with its full
  history (multi-repo split, step R3, jouleon/jouleon#322). The code equals `jouleon-core` 2.17.1
  of the monorepo (main fa8a84a); the major version marks the new way the crate is obtained (Git
  tag of this repo instead of a path in the monorepo).
