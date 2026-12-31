# Changelog

All notable changes to `jouleon-core` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [5.1.0] - 2026-12-31

### Added

- `circuit::thermal_run::heating_curve`: temperatures over time of a thermal network that has only constant heat
  sources, without a circuit and without devices. `heating_times` gives points that show fast and slow parts.
- `ThermalNetwork::time_constant_sum`: how long a thermal network takes to heat up.

## [5.0.1] - 2026-12-30

### Changed

- Faster circuit simulation with the same results: converters in the time domain take 7 to 15 % less solver time,
  steady states 13 to 33 % less and RC ladders with 100 to 10,000 stages 42 to 62 % less. The LU factors of a known
  pattern are refactorised in place, the factors of event steps are kept in a pool of limited size, and a run that
  records only some signals calculates only those rows of the recurring step.

## [5.0.0] - 2026-12-30

### Breaking

- `losses::MosfetParams` has the new field `freewheel` (`FreewheelData`; the default states nothing and gives the
  same losses as before; optional in files), `losses::DiodeParams` the new field `recovery` (optional in files) and
  `circuit::losses::DeviceLosses`, `topology::DabSwitch` and `topology::ResonantSwitch` the new field `turn_on`.
- `losses::LossWarning` has the new variant `TurnOnEnergyMismatch` (`losses::turn_on_warning`).

### Added

- The turn-on energy of a MOSFET fits the freewheeling device of the converter (jouleon/jouleon#466). A part can
  state the kind of diode its E_on was measured with and a second E_on for the other kind; `MosfetParams::turn_on_energy`
  takes the one for the device that carried the current before. Buck, half bridge, boost, flyback in CCM, push-pull
  and the hard-switched positions of the other converters use it in mode 1 and mode 3, circuits of their own find the
  freewheeling device at each switching instant.
- `losses::TurnOnBasis`: whether the turn-on energy of a position contains a recovery, none, or does not fit, with
  the direction of the error (`turn_on_basis` of the operating points, `DeviceLosses::turn_on` of a simulation).

## [4.0.0] - 2026-12-29

### Breaking

- `losses::MosfetParams` has the new fields `e_on_tc` and `e_off_tc` (1/K, 0: no temperature dependence, as before;
  optional in files). `MosfetParams::switching_loss` and `HardSwitchedCurrents::mosfet_switching_losses` take the
  junction temperature.
- `topology::FlybackOperatingPoint` has the new field `c_oss` (F, 0 as before; optional in files).

### Added

- Switching energies of a MOSFET that depend on the junction temperature, in every converter and in mode 1 and mode 3
  (`MosfetParams::switching_energies`). A datasheet E_on contains the recovery of the freewheeling body diode, which
  grows with the temperature.
- The flyback counts the energy of the output capacitance of its switch, as far as it is larger than the turn-off energy.

- `topology::resonant_exact`: exact periodic steady state of the CLLC and the bidirectional CLL with the
  on-resistances in the current path (`steady_state`, `exact_losses`, `exact_losses_coupled`,
  `exact_losses_coupled_shared_heatsink`). The first-harmonic approximation of `losses` misses the squares of the RMS
  currents by up to a factor of three away from the resonance; it stays as an estimate.
- `losses::leakage_turn_on_factor`: part of the hard turn-on energy that is left when the current commutates through a
  leakage inductance. An estimate: within 0.12 of simulated edges at 24 V, up to 0.3 too high at 48 V or with a fast
  gate. `PushPullOperatingPoint::losses_with_leakage` and `assumed_leakage` use it in mode 1,
  `PushPullTemplate::with_leakage` sets the leakage of the circuit template, `clamp_loss` is the loss of the drain
  clamps.

### Changed

- `simulate_periodic` with coupled junction temperatures searches T_j of a buck, boost or half bridge with long steps
  and solves the steady state once more with `h_max`: usually 1.4 to 1.7 times faster. Losses, waveforms and the output ripple
  keep their accuracy; T_j is within 5 mK of T_a + R_th·P.
- The junction temperatures of a simulated push-pull or full bridge settle within the noise of its rectifier losses.
  Before, some operating points ran through all 500 passes of the thermal iteration (16 s) and failed.
- The flyback in CCM with a leakage inductance counts the turn-on energy that the leakage leaves
  (`leakage_turn_on_factor`) and the recovery of the rectifier. Both were zero in mode 1 and mode 3.
- The simulated full bridge (mode 3) counts the recovery of rectifier diodes, as mode 1 does.
- The simulated push-pull (mode 3) counts the turn-on energy of the switches, lowered by the leakage, and the recovery of
  the rectifiers. Both were zero, because ideal switches commutate through a leakage at zero current.
- The leakage that the push-pull template assumes no longer grows without limit for a small ripple.

## [3.15.0] - 2026-12-29

### Added

- `circuit::ControlLoop::drives`: a controller sets switching frequencies, phase shifts, switch states and comparator
  levels as well as duty cycles. `ControlLoop::comparators` call it between the samples at the located instant
  (hysteresis, zero-current detection, peak current with slope compensation), and
  `ControlSignal::JunctionTemperature` feeds back a junction temperature.
- `ElementKind::Thyristor` with `Circuit::thyristor`, firing pulses relative to a line voltage (`Pwm::firing`), its
  conduction loss, and `circuit::thyristor::turn_offs`: hold-off times compared with the turn-off time t_q. The rest of
  the on-state voltage after the end of the current (resistive load, RC snubber) is no forward voltage.
- `circuit::frequency_response`: small-signal response of a switched circuit around its periodic steady state, without
  averaging, from a source, duty cycle, phase shift or frequency to any voltage or current; input and output impedance;
  `loop_gain` measures the loop gain with any controller, and `LoopMargins` gives crossover and margins.

### Fixed

- Several inductors that meet in a part of the circuit behind blocking devices no longer end in `StepTooSmall`: bridge
  rectifiers with a line inductance run. The limit is the one of a single inductor in series with a blocking device:
  r_off·Σ 1/L of the inductors, with r_off of the blocking devices in parallel, has to be at least 1000/h_max (36 kΩ at
  1 mH and steps of 28 µs). Below it the steps resolve the transient in r_off: the run can take very many steps
  or end with an error.
- The magnetic energy that a blocking device takes when an inductor current has no other way is part of
  `PowerBalance::p_dissipated`.

## [3.14.0] - 2026-12-29

### Added

- `Circuit::switching_transient_recorded` with `Recording`: a run that keeps only the chosen node voltages and
  element currents. The limit `MAX_RECORDED_VALUES` counts the kept waveforms.

### Changed

- Transient with switches and diodes: recurring steps of a linear circuit are one matrix product (`step_map`), and
  the step loop reuses its memory. 1.5 to 2.1 times as fast (flyback of the benchmark, `rel_tol` 1e-6: 124 ms to
  78 ms); same steps, results within rounding.
- Periodic steady state (shooting): the monodromy matrix comes from the state matrices for any number of states, the
  period integrations share their factors, a Newton step that fails is replaced by a shortened transient, and the
  second period starts from the last Newton step. Over 1500 random operating points of 15 converters it takes a
  tenth of the time and finds the solution in 1442 instead of 1406 cases.
- The search for a steady state goes on while the Newton step that is left is large, not only the residual, which is
  misleading where a state decays slowly (a large capacitor at a small load). Where further steps lead no closer, the
  residual and the losses decide as before.
- `PeriodicSolution::waveforms` counts the steps, factorisations and linear solves of the whole search, no longer those
  of the last two periods.
- Electro-thermal coupling: no loss evaluation after the iteration has converged, and Anderson acceleration of a fast
  iteration. `simulate_periodic` returns the last pass of the iteration instead of another steady state. The B6 example
  with coupled junction temperatures takes 44 ms instead of 252 ms.
- `MAX_FD_STATES` and `MAX_LINE_SEARCH` have no effect any more.

## [3.13.1] - 2026-12-29

### Changed

- Detailed transient (double pulse, conducted and radiated emission with real edges): Newton runs on the ports of
  the devices, and the circuit is factorised once per step. Conducted emission 1.49 s to 0.76 s, double pulse
  56 ms to 32 ms on the reference cases. There the results agree within 1e-9, elsewhere within the error tolerance of the run.

## [3.13.0] - 2026-12-28

### Added

- Junction temperature over time of a switched circuit (`circuit::thermal_run`): conduction losses and
  switching energies heat the transient thermal network during the run, the device parameters follow T_j
  at a stated interval, and `periodic_junction_temperature` gives the ripple of a periodic steady state
  (jouleon/jouleon#421).
- Losses of a circuit over the operating points of a load profile (`circuit::operating_points`,
  jouleon/jouleon#421).
- Fixed temperatures and constant heat sources in `ThermalNetwork`; energies at one instant, periodic
  state and settable node temperatures in `ThermalTransient` (jouleon/jouleon#421, #422).
- Saturable inductor (`ElementKind::SaturableInductor`) and voltage-dependent capacitor
  (`ElementKind::NonlinearCapacitor`) with a table of flux or charge (`circuit::ReactiveCurve`: from
  L(i), a magnetic path with gap, or a DC-bias derating) in the transient and the periodic steady state;
  core loss with the flux density of the characteristic; `Circuit::linearized` for small-signal and EMC
  calculations (jouleon/jouleon#423, #424).
- `PermeabilityBias::from_saturation`: permeability roll-off of a material of which only μ_r and B_sat are
  known, e.g. a ferrite (jouleon/jouleon#423).

### Fixed

- Periodic steady state with a pulse source whose edge falls on the end of the period: rounding gave the
  source the value before or after the edge in turn, and the calculation ended with "no convergence".
- Loss calculation of a circuit whose current changes from the antiparallel diode to its IGBT (current through
  zero while the gate is on): the leakage of the off state at that instant was reported as "conducts reverse
  current".

## [3.12.0] - 2026-12-28

### Added

- Measuring receiver of CISPR 16-1-1 bands C and D with 120 kHz bandwidth (`emc::Band`,
  `Receiver::for_band`, jouleon/jouleon#453).
- Currents that radiate, from the circuit with real switching edges from 30 MHz to 300 MHz
  (`emc::source_currents`, jouleon/jouleon#453): the common-mode current of a supply cable over a plane, at the place
  where it is largest, and the currents of elements, as readings of this receiver.
- `emc::radiated::Cable::way`: the way of the current with the pieces down to the plane.

## [3.11.0] - 2026-12-28

### Added

- Estimate of the radiated emission from 30 MHz to 300 MHz (module `emc::radiated`,
  jouleon/jouleon#453): field strength of a cable with common-mode current and of a small loop at 1 m on a bench
  with a ground plane and at 3 m and 10 m on a test site. Every element has its complete field, near-field
  terms included, so the same calculation holds at every distance. What is not known about the cable is
  calculated in all cases and gives a band; `Transfer::allowed_current` gives the current at which the
  field reaches a limit.

## [3.10.0] - 2026-12-28

### Added

- Measuring receiver according to CISPR 16-1-1, band B (`emc::Receiver`, `ReceiverSpectrum`): peak,
  quasi-peak and average reading of a line spectrum (jouleon/jouleon#448).
- Conducted emission of circuits that repeat with 10 Hz to 20 kHz, such as sine PWM, PFC and mains
  rectifiers, with ideal and with real edges: the period is calculated piece by piece and read by the
  receiver (`EmissionDetail::receiver`, jouleon/jouleon#448).
- Module `power`: `signal_spectrum` (harmonics, THD relative to the fundamental and to the RMS value),
  `power_figures` (P, S, Q1, cos φ1, power factor) and `total_power` of several phases
  (jouleon/jouleon#419, #420).
- Module `mains`: harmonic currents next to a table of limits, with THC and PWHC
  (jouleon/jouleon#449).

## [3.9.0] - 2026-12-28

### Added

- `Circuit::ac_analysis`: sinusoidal steady state of a linear circuit over the frequency, with
  transformers and controlled sources (jouleon/jouleon#442).
- EMC filters (module `emc`): `insertion_loss` for the common and the differential mode,
  `output_impedance` with resonances and the margin to the negative input resistance of the
  converter (jouleon/jouleon#442); `required_attenuation`, `design_filter`, `y_capacitance_limit`
  and `damping_branch` give start values for the parts (jouleon/jouleon#444).
- `CommonModeChoke`: common-mode choke with a complex permeability over the frequency, as an
  impedance and as a network of R, L and C in a circuit; flux density and losses
  (jouleon/jouleon#443, jouleon/jouleon#445).
- Real switching edges for transformers and IGBTs (jouleon/jouleon#447): the detailed transient
  takes transformers, `IgbtModel` describes an IGBT with tail current and antiparallel diode
  (`DetailedCircuit::igbt`, `DetailWindow::circuit_with`). The disturbance voltage of a full bridge
  with a transformer and of a half bridge with IGBTs agrees with ngspice within 0.15 dB.
- `emc::conducted_emission_with`: IGBTs with real edges, and the currents of elements and the
  losses of the devices over the evaluated period.

### Fixed

- Two inductors in series, a common-mode choke in both lines of a circuit without another path to the
  reference, a winding in series with an output inductor and a current source in series with an
  inductor no longer end with `SingularMatrix`: the switching transient solves cut sets of inductors
  like it solves loops of capacitors.

- The periodic steady state from the state matrices keeps the charge of nodes that only capacitors
  connect and the flux of inductors in parallel, instead of an arbitrary value.

### Changed

- `emc::conducted_emission` with a line filter: the spectrum comes from the waveforms of the switches
  and an AC analysis of the rest of the circuit, so that the oscillations of the filter need no
  settling periods. A half bridge behind a filter agrees with ngspice within 0.2 dB after two
  settling periods (the integration alone needs about 40). Without a filter the levels still
  agree with it within 0.15 dB.
- Shooting with more than `circuit::MAX_FD_STATES` states takes the monodromy matrix from the state
  matrices instead of one period integration per state. The steady state is the same within the
  tolerance.

## [3.8.0] - 2026-12-27

### Added

- Conducted emission from 150 kHz to 30 MHz (module `emc`, jouleon/jouleon#435):
  `conducted_emission` calculates the disturbance voltage of a circuit at two artificial networks
  (`ArtificialNetwork`, 50 µH and 5 µH) in dBµV, with its common-mode and differential-mode parts,
  with ideal switches or with real switching edges over whole periods. `LimitLine` and
  `Disturbance::margins` compare it with a limit. A half bridge agrees with ngspice within 0.1 dB.
  A fundamental frequency below 9 kHz (sine PWM, mains rectifiers) is refused: it needs a model of
  the measuring receiver.
- `emc::harmonics`: amplitude, phase and mean value of a signal over one period, exact for the
  uneven time steps of the solver (core part of jouleon/jouleon#419).

## [3.7.0] - 2026-12-27

### Security

- Circuit transients have a memory limit: a run keeps at most `circuit::MAX_RECORDED_VALUES`
  waveform values (2²⁷, 1 GiB). A run that needs more is refused with `InvalidParameter`, before
  the first step where `t_stop / h_max` already shows it. Until now only the number of steps was
  limited, so a large circuit could use all memory. Longer runs are possible with `record_from`.
  Results of runs within the limit are unchanged.

## [3.6.1] - 2026-12-25

### Fixed

- Phase-shifted full bridge with a large leakage inductance: valid operating points were refused
  with "the duty-cycle loss leaves no operating point". The intervals now come from a closed form
  instead of a search, which covers every point up to D = 1. The limit is
  `n·V_out/V_in + 4·L_lk·f_sw·(I_out + ΔI/2)/(n·V_in) ≤ 1`, and the error message names it. A valley
  current below zero is reported as DCM. Results of points that worked before are unchanged.

## [3.6.0] - 2026-12-25

### Added

- Inductor of every topology with a plain filter inductor (module `topology::inductor`,
  jouleon/jouleon#398): `inductor_waveform` of the buck, boost (CCM and DCM), half bridge,
  push-pull and full bridge gives the inductance, the current of one period and the excitation
  for a magnetics design; `InductorWaveform::losses` and `losses_coupled` give core and winding
  loss. `HalfBridgeOperatingPoint::inductance`.
- Output capacitor (jouleon/jouleon#399): `output_capacitor_current` of the buck, boost,
  half bridge, push-pull, full bridge and flyback with the RMS current, the ESR loss and the voltage ripple
  with ESR (`passives::CapacitorCurrent`, `passives::esr_loss`); `PeriodicResult::capacitor` for
  a simulated circuit.
- `losses::LossBalance`: `LossTotal` with the loss of the output capacitor.

### Fixed

- `InductorParams::losses_from_current_waveform` (inductor losses of the simulation modes 2 and
  3) uses the temperature dependence of the core loss (`steinmetz_t`). Before, only the analytic
  buck used it.

## [3.5.0] - 2026-12-24

### Added

- `DoublePulse::run_to_end`: the window of a double pulse grows until both edges finish and the
  reverse recovery is over.
- `DoublePulseResult::loss`: loss of a period with hard switching. The sum of the energies and
  `loop_loss` counts a part of the turn-off twice.
- `MosfetModel::threshold_voltage` at a drain-source voltage and a junction temperature.

### Fixed

- `EdgeFigures::di_dt` of a turn-off is finite and covers the whole fall of the current when the
  current falls before the voltage rises. Before, it was too large with a capacitance at the
  switching node (up to inf), and by some percent for a fast GaN device or a small current.
- `EdgeFigures::loop_loss` of a turn-off with a capacitance at the switching node: the load current
  charges the node without a loss. Before, the turn-off loss for zero-voltage switching
  (`SwitchingTables::e_off_heat`) was several times too large there. The static loss of the
  freewheeling device now counts from the time at which it conducts.
- `DoublePulse::tables` no longer cuts off a long reverse recovery.

## [3.4.0] - 2026-12-24

### Added

- Detailed transient (module `circuit::detailed`): real switching edges next to the ideal
  switches of the switching transient. `MosfetModel` has a channel current that depends on V_GS
  and V_DS, voltage-dependent capacitances and a body diode with reverse recovery, all from
  datasheet values; `DetailedCircuit` solves it with gate drivers and package inductances
  (variable-step TR-BDF2, Newton in every step).
- `DoublePulse`: turn-on and turn-off of a half bridge at one current, voltage and temperature
  with E_on, E_off, E_rec, slopes and peaks; `DoublePulse::tables` gives the energies as
  `SwitchingEnergyTable`s, for hard and for zero-voltage switching.
- `DetailWindow`: a short window of a `SwitchingResult` again with the real devices, started
  from the currents and voltages of the ideal run.

## [3.3.0] - 2026-12-24

### Added

- Controller design (module `circuit::control_design`): `ControlPlant::design` finds the gains of
  a digital PI or PID voltage controller for a buck or boost converter from V_in, V_out, load, L,
  C, resistances, switching frequency, sampling period and computation delay. It keeps a phase
  margin, a gain margin, a maximum sensitivity and a largest crossover frequency at the full and
  at the smallest load, and picks the gains with the smallest time-weighted error after a load
  step and an input step. `ControlPlant::analyse` gives the same figures (`LoopFigures`) for given
  gains. The plant is the exact small-signal discrete-time model of the switched converter.
- `circuit::step_response`: overshoot, undershoot, settling time, remaining error and remaining
  ringing of a waveform after a step.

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
