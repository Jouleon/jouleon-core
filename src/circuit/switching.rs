//! Adaptive-step transient analysis of switched circuits (simulation mode 3).
//!
//! **Switch states.** Controlled switches follow their [`Pwm`] gate; every gate edge is a
//! breakpoint, so steps land exactly on it. Diodes change state by sign: on → off when the
//! current falls below zero, off → on when v_ak rises above V_F0 (both with the hysteresis
//! `abs_tol`). An [`ElementKind::Igbt`] is a diode (threshold V_CE0) that may only be on while
//! its gate is high; a falling gate edge turns it off. An [`ElementKind::Thyristor`] is a diode
//! (threshold V_T0) that needs its gate only to turn on: once it conducts, it stays on until its
//! current ends. A sign change inside a step is located by linear interpolation of the indicator
//! (current or v_ak − V_F0) and the step is retaken to that instant (up to
//! [`MAX_EVENT_REFINEMENTS`] times); a crossing within max(1e-9·h, h_min) of the step end is
//! taken at the step end (a retake would be shorter by less than h_min; two diodes that cross
//! together differ by round-off, and the retakes alternated between them until the
//! refinements ran out, #359). Only an indicator that is already violated at the step
//! start is flipped there; a crossing within `max(1e-9·h, h_min, δ_res)` (or the time
//! resolution) from its start while the indicator is still positive (a diode current of a few
//! `abs_tol` that reverses steeply) is taken as one step of that minimum length with the state
//! change at its end (at the end of the current step if the error control already cut it that
//! short), so no step is shorter than h_min (except one that ends on a breakpoint). Flipped at
//! the start, such a diode would carry its small forward current through r_off, and settling
//! would turn it on again. δ_res = √(ε·K/|ġ|) is the round-off limit of a current sign change:
//! every current of a step of length h carries about ε·K/h of round-off from the capacitor
//! companions, K = Σ 4·C·|v| (Vlach & Singhal ch. 13), while the indicator only moves by
//! |ġ|·h. Below δ_res the location sees round-off, not the crossing: it retook ever shorter
//! steps (down to h_min) that each added that round-off to the trapezoidal history, and the
//! period map of a resonant converter jumped by ~3e-7 relative between neighbouring start
//! states (`tests/circuit_event_resolution.rs`).
//!
//! **Events.** At an event instant t_e the left-limit solution is stored, the switch states are
//! updated and a consistent right-limit solution is solved with the capacitor voltages and
//! inductor currents held (they are continuous): capacitors as voltage sources, inductors as
//! current sources. Diode states are then settled one change at a time (turn the most negative
//! current off, else the largest forward voltage on) until no diode violates its condition.
//! At a gate edge all diodes start from off, so that a commutation such as "high side on while
//! the low-side body diode conducts" never assembles a short loop. Both limits are stored at
//! t_e (two points with the same time). Integration restarts from that right limit with the
//! trapezoidal rule. No backward-Euler step is needed: trapezoidal ringing comes from an
//! inconsistent derivative at a discontinuity, and the right limit carries the consistent
//! capacitor currents and inductor voltages (Vlach & Singhal ch. 13); a BE start step would
//! instead leave its first-order secant derivative as an undamped trapezoidal alternation.
//! (Stiff off-state loops are the exception, see below: they are not held but relaxed.)
//! An off element turns on in the settling only when its forward voltage exceeds both
//! `abs_tol` and r_off·4ε·max|i|: the off-state voltage is i·r_off, and a current that the
//! consistent solve gives as zero carries about ε·max|i| of KCL round-off, which r_off turns
//! into microvolts. With the bare `abs_tol` (1e-9 V), a diode pair turned off at its located
//! current zero was turned on again by that round-off and its turn-off came a step late, on
//! one side or the other of the event depending on the last bits of the LU (#359). The step
//! loop keeps the bare `abs_tol` for the off-state indicator: an element that the settling
//! leaves off below that round-off level shows as violated at the next step start, where the
//! settling keeps it off again and a short step follows (the zero-flip path).
//!
//! **Ideal elements.** r_on = 0 is exact: the on-state is the branch equation v_a − v_b = V_F0
//! (no 1/r_on conductance), so "r_on = 0 means ideal switch" needs no tiny substitute value.
//! The off state keeps a finite r_off, so that no node floats and the consistent solve stays
//! regular; its leakage V/r_off is part of the result. An ideal switch or on-diode in a loop
//! with only voltage sources or capacitors is a short and gives [`Error::SingularMatrix`]; so
//! does a cut set of current sources alone. For this rule a VCVS and the output of an ideal
//! amplifier are voltage sources, the two inputs of an ideal amplifier are a short between
//! them, and a VCCS is a current source. A loop of only capacitors and such voltage branches,
//! without a switch or diode in it, is not a short and is solved (next paragraph).
//!
//! **Capacitor loops (#303).** In a loop of capacitors alone, or of capacitors with voltage
//! sources, VCVS and the virtual short of ideal amplifiers (a capacitive divider on a source,
//! the partial capacitances of a capacitance matrix, a capacitor across a source, the
//! differentiator and the charge amplifier with an ideal amplifier), the capacitor voltages
//! are not independent: a loop law Σ y_k·v_k + Σ y_j·V_j(t) = 0 ties them to each other and
//! to the source values V_j (Kirchhoff's voltage law; y = ±1, or a VCVS gain). The
//! consistent solve holds every capacitor as a voltage source, so its voltage rows are
//! linearly dependent and the matrix is singular; the loop current is not a function of the
//! states. This is a differential-algebraic system of index 2 (Brenan, Campbell & Petzold,
//! *Numerical Solution of Initial-Value Problems in DAEs*, SIAM 1996, §2.3 and §6.4; SPICE
//! handles it with the companion models alone and has no consistent solve). When the
//! consistent matrix turns out singular the loops are searched once: Gaussian elimination
//! over the voltage rows of the voltage sources, VCVS, ideal amplifier inputs and, last, the
//! capacitors; a capacitor row that reduces to zero closes a loop, and the combination of
//! rows that cancelled it is the loop law. Then:
//! - *Consistent solve.* The row of that capacitor is replaced by the time derivative of the
//!   loop law, Σ y_k·i_k/C_k = −Σ y_j·dV_j/dt ([`super::Waveform::derivative`]; i_k = C_k·dv_k/dt).
//!   The system is regular again and gives the loop currents exactly, e.g. C·dV/dt for a
//!   capacitor across a source.
//! - *Steps.* The step systems need no change: a capacitor is a companion conductance there
//!   (2C/h, or C/h), and the loop law holds at the step end because the node voltages
//!   satisfy it. The companion current of a loop capacitor, however, is only the secant
//!   (2C/h)·Δv − i₀, which alternates when i₀ is not exact. After every accepted step the
//!   consistent solution at the step end therefore replaces the step solution (one more
//!   solve with a cached factorisation), so recorded currents and the next step's history
//!   carry the exact loop currents. In a switch state with stiff off-state loops the step
//!   solution is kept (the consistent solve would hold the relaxed currents), and the loop
//!   currents are those of the trapezoidal companion, second order in h.
//! - *Charge redistribution.* Start values that violate a loop law (relative residual above
//!   [`LOOP_LAW_TOL`]; e.g. a DC source on a divider of empty capacitors) and a jump of a
//!   source in a loop ([`super::Waveform::Step`], [`super::Waveform::Pulse`]) move charge
//!   through the loop in zero time: the same charge Δq flows through the capacitors in
//!   series, Δv_k = Δq/C_k, as much as the loop law needs (charge conservation at every node
//!   that only capacitors connect; an impulse of current, whose energy difference is lost
//!   or delivered by the source). It is computed with backward-Euler steps of the lengths
//!   h = [`JUMP_STEP_FRACTION`]·h_max and h/2 from the same state, extrapolated to h = 0
//!   (2·x(h/2) − x(h)): the capacitor conductances C/h carry the loop charge, the other
//!   elements shift the result by a term linear in h (h/τ for a time constant τ at the
//!   loop, R·C or √(L·C)), and the extrapolation leaves about (h/τ)²/2 for h ≪ τ (for
//!   h ≳ τ, a loop time constant below 1e-9·h_max, the start value is off by up to the
//!   whole jump, an error that decays within τ). Only the capacitor voltages are taken from
//!   it, inductor currents and switch states stay. A run that starts this way records only
//!   the state after it ([`SwitchingResult::start_redistributed`]). A source jump in a loop
//!   is a breakpoint: the step ends on it with the sources at their left limit, the charges
//!   redistribute with the sources at their right limit, and both limits are recorded (two
//!   points with the same time, like an event; it is not listed in the events). A jump
//!   within [`JUMP_SNAP_FRACTION`]·h_max of a gate edge, a period start or the end of the
//!   run is taken at that breakpoint (edges that are meant to coincide differ by rounding),
//!   and a gate edge up to 1e-7·T after a jump (the look-ahead of the gate states) is
//!   switched at the jump. The window is max([`JUMP_SNAP_FRACTION`]·h_max, 4·ε·|t|), the
//!   second for long runs where the rounding of t is larger. Jumps of several sources
//!   within the window are taken together. A run that ends on a jump ends on its left
//!   limit.
//! - *Energy.* The current impulse is not part of the recorded currents, so integrals of
//!   the recorded waveforms miss its charge and energy. At an edge of height ΔV of a source
//!   in series with the capacitance C_s of the loop (C1·C2/(C1 + C2) for two capacitors) the
//!   source delivers V_new·C_s·ΔV, the stored energy jumps by C_s·ΔV·(V_old + V_new)/2, and
//!   ½·C_s·ΔV² is lost in the impulse. The power balance of a window
//!   ([`super::losses::PowerBalance`]) holds the stored-energy jump but neither the impulse
//!   energy of the source nor its loss: its residual is minus the stored-energy jumps over
//!   the window, and the impulse loss is in neither `p_dissipated` nor the residual (over a
//!   whole pulse period the jumps cancel and the residual is about 0, although C_s·ΔV² was
//!   lost).
//!
//! **Inductor cut sets.** A part of the circuit that only inductors, windings and current sources
//! connect to the rest (two inductors in series, a common-mode choke in both lines of a circuit
//! without another path, the centre tap of a rectifier with an output inductor) is the dual case: its
//! current law Σ s_j·i_j + Σ s_j·I_j(t) = 0 ties the inductor currents to each other, the consistent
//! solve holds all of them, and nothing fixes the potential of the part. When the consistent matrix
//! turns out singular, the parts are searched in the graph of the other elements (a switch or diode
//! connects its nodes in every state; a part that a VCCS leaves is not solved). Then, as for the loops:
//! - the row of one held current per law is replaced by the time derivative of the law,
//!   Σ s_j·di_j/dt = −Σ s_j·dI_j/dt with di/dt = v/L, or L⁻¹·(v − R·i) of a transformer; the current
//!   itself follows from the current law;
//! - after every accepted step the consistent solution gives the inductor voltages;
//! - start values that violate a law, and a jump of a current source in it, move flux in zero time:
//!   the backward-Euler step of the charge redistribution gives the currents after it (the flux
//!   linkage of every loop through the inductors is conserved, ½·L_s·Δi² is lost).
//!
//! Limits:
//! - The loop search sees the voltage laws of the voltage rows only. A capacitor whose
//!   voltage is fixed through resistors (the load capacitor of an ideal inverting or
//!   non-inverting amplifier, whose output follows from the feedback resistors; a capacitor
//!   at a VCVS that is controlled through a resistive divider) is not found and stays
//!   [`Error::SingularMatrix`]. [`super::Circuit::op_amp_single_pole`] (also with
//!   r_out = 0) or a resistor in series with the capacitor solves these.
//! - A loop that closes through an ideal on-state switch or diode stays an error (it would
//!   redistribute charge at every turn-on; give the switch an r_on or the capacitor a
//!   series resistance), and so does a loop of voltage branches without a capacitor.
//! - A kink of a [`super::Waveform::Pwl`] source in a loop is not a breakpoint: the loop
//!   current jumps there, a recorded point at the kink carries the right-hand derivative,
//!   and the step across it is second order like any step over a kink.
//! - During the redistribution the diodes keep their state and are settled after it.
//! - The fixed-step [`super::Circuit::transient`] from
//!   [`super::InitialCondition::Elements`] does not solve capacitor loops (it has no loop
//!   search) and returns [`Error::SingularMatrix`].
//!
//! **Stiff off-state loops.** An inductor or transformer winding whose current can only flow
//! through off-state switches and diodes (a primary half winding of a push-pull while its
//! switch and clamp block, the secondary of a flyback during the on-time, a DCM inductor while
//! both its switch and its diode block) forms a loop with the time constant τ = L/r_off
//! (1e-16 s for 0.1 µH and 1e9 Ω). The trapezoidal rule does not damp such a mode: its
//! amplification (1 − h/(2τ))/(1 + h/(2τ)) tends to −1 for h ≫ τ, so any change of the
//! quasi-static current (V/r_off, e.g. when the emf of the other windings changes) leaves an
//! undamped alternation that the error control cannot reduce, and the run ends with
//! [`Error::StepTooSmall`]. Such elements are detected per switch state (graph test, below)
//! and treated as quasi-static:
//! - their branch rows use backward Euler, which is L-stable (amplification
//!   1/(1 + h/τ) → 0; Hairer & Wanner, *Solving ODEs II*, §IV.3), so the mode relaxes to its
//!   quasi-static value within one step; the other rows of the step keep the trapezoidal rule
//!   (each row discretises its own winding equation, so the rule may differ per row;
//!   `Magnetics::stamp_matrix_rows`), and these states are left out of the error control;
//! - at an event the consistent right limit first holds their currents (a large current in
//!   such a loop drives v = i·r_off and so turns on the clamp or diode that takes it over);
//!   if no diode changes, the loops are relaxed: their current becomes free and their own
//!   di/dt zero (the limit τ → 0: a stiff inductor is a short, a stiff winding carries the
//!   emf Σ_l L_kl·di_l/dt of the conducting windings l of its transformer). This places a
//!   diode turn-on driven by that emf (the flyback rectifier at the switch turn-off) at the
//!   event itself instead of a located crossing after it. The relaxed currents replace the
//!   held ones in the state; a current that no diode takes over is dissipated at the event
//!   (physically in the off-state resistance within a few τ).
//!
//! Several inductive elements that meet in a part of the circuit which only off-state elements connect
//! to the rest otherwise (the line inductances and the smoothing inductor of a bridge rectifier, a
//! secondary winding in series with an output inductor) have the same stiff mode for the sum of their
//! currents, with the time constant 1/(r_off·Σ 1/L). Such a *stiff cut set* is treated like the
//! inductor cut sets above, in the switch states in which it exists: the current law, with the leakage
//! of the off-state elements, gives the current of one element, the derivative of the law replaces
//! its row in the consistent solution, and that solution is taken at the end of every step. At an event
//! the currents are held first, so that a diode takes over a current that has no other way; what is
//! left of a violated law moves flux ([`Engine::join_currents`]). A part with a VCCS or with a current
//! source that varies in time is left to the trapezoidal rule.
//!
//! Detection: in the graph of the conducting non-inductive elements (resistors, capacitors,
//! voltage sources, VCVS and amplifier outputs, switches and diodes in the on state; not the
//! current sources and VCCS), an inductor or winding is stiff
//! when its terminals lie in different components, it is the only inductive element between
//! them (a bridge of the graph of those components and the inductive elements; an inductive
//! element that shares a cut set with others keeps the trapezoidal rule), and the bound τ ≤ L̂·G_cut ≤
//! [`STIFF_TIME_CONSTANT_FRACTION`]·h_max holds, with G_cut the summed off-state conductance
//! across its cut and L̂ its inductance (for a winding the trace of its transformer's
//! inductance matrix, an upper bound of every eigenvalue). A loop through a moderate r_off
//! (τ resolvable by the steps) stays trapezoidal and error-controlled. So does a loop whose
//! cut is crossed by a VCCS while a controlled element senses the voltage across the cut (its
//! control nodes lie on both sides): that VCCS is a conductance g_m, not a leakage, e.g. a
//! VCCS controlled by its own terminal voltage. The test errs on that side: any controlled
//! element that senses the cut voltage disables the relaxation once a VCCS crosses the cut,
//! at the price of the undamped mode in the node voltage (the currents stay right). Not
//! detected, both knife-edge cases: a VCVS in series with the loop whose gain multiplies the
//! off-state voltage (the loop resistance is then (1 + gain)·r_off; a gain of −1 makes the
//! loop resolvable), and a VCCS across the cut that is controlled by the voltage of a
//! current-sense resistor R_s in the loop with g_m·R_s = 1 (it then carries the whole loop
//! current past the off-state elements).
//!
//! **Step control.** The local truncation error (LTE) of each state x (capacitor voltage,
//! inductor current; not the stiff off-state loops) is estimated from divided differences of
//! the accepted points since the last event: trapezoidal LTE = h³/12·|x‴| with
//! x‴ = 6·f[t₀,…,t₃] (third divided difference; Hermite form f[t₀,t₀,t₁,t₂] with the exact
//! x′₀ of the right limit on the second step after an event). The first step after an event
//! has no x‴ estimate yet; its LTE is estimated by step doubling,
//! 4/3·|x(two h/2 steps) − x(one h step)| (Richardson extrapolation for order 2; Hairer,
//! Nørsett & Wanner I, §II.4). A
//! step is accepted when LTE ≤ `abs_tol + rel_tol·max|x|` (max over the run) for every state.
//! For a transformer winding k, max|x| is at least the largest current of its transformer
//! referred to its turns, max_l N_l·|i_l| / N_k: the windings share one core, and the step
//! solve gives each winding current only relative to the ampere-turns of the transformer
//! (the inductance matrix L_m·n·nᵀ + diag(L_σ) is nearly singular for L_m ≫ L_σ). A winding
//! that starts a period without current (the idle secondary half of a push-pull) otherwise
//! had a limit of abs_tol (1e-9 A) against a round-off of ~1e-6 A, and the error control
//! shrank the first step after its rectifier turned on until [`Error::StepTooSmall`], or not,
//! depending on the last bits of the LU (#359). The per-step bound of a winding current is
//! therefore relative to the referred ampere-turns of its transformer, not to its own
//! current: a small auxiliary winding current next to large load currents is integrated less
//! accurately at the same rel_tol (about 10× in a 31 mA auxiliary next to 10 A, #362).
//! With the trapezoidal rule this bounds the error per step, not the global error: with order 2
//! the global error grows like C·rel_tol^(2/3) (C about 10 to 1000, depending on run length and
//! oscillation), unless `dt_max` limits the step.
//!
//! **Non-linear inductors and capacitors (#423, #424).** A [`ElementKind::SaturableInductor`] or
//! [`ElementKind::NonlinearCapacitor`] has a piecewise-linear characteristic y(x), the flux ψ(i) or the
//! charge q(v) ([`super::ReactiveCurve`]). The state stays x (current or voltage), the step integrates y:
//! y(x₁) = y(x₀) + h/2·(y′₀ + y′₁) for the trapezoidal rule, so flux and charge are conserved for
//! every characteristic and step length. In the segment s with y = y_s + k_s·(x − x_s) this is the
//! companion model of a linear element k_s whose history value is the x at which the line of the
//! segment has the value y(x₀). The segment of the step end is found by solving with the segments of
//! the step start and moving to the segments of the solution; if that does not settle within a few
//! rounds, the way from the step start to the solution is followed and one segment is changed at
//! each boundary (J. Katzenelson, "An algorithm for solving nonlinear resistor networks", Bell
//! Syst. Tech. J. 44(8), 1965), which ends for increasing characteristics between passive
//! elements; else the step is shortened. The factors are cached per set of segments.
//!
//! The error estimate is that of y, divided by the slope at the step end. Because the waveforms are
//! linear between the points, a step is also shortened until the characteristic leaves the straight line
//! between its two points by at most 10·`rel_tol` of the largest value: a current peak behind the
//! knee is resolved also where a constant voltage makes the flux exactly linear. In the laws of
//! capacitor loops and inductor cut sets and in the derivatives at an event the incremental value at
//! the state counts, for the bound of a stiff off-state loop the largest one. SDIRK4 is not used.
//!
//! **SDIRK4 for error-controlled steps (#262).** In a circuit without switches, IGBTs and
//! diodes whose sources are all smooth (DC or sine, [`super::Waveform::is_smooth`]), a step
//! whose length the error control sets (h < h_max) is taken with SDIRK4 instead
//! (Hairer & Wanner, *Solving ODEs II*, §IV.6, Table 6.5): five singly diagonally implicit
//! stages, each a backward-Euler companion of step γ·h with γ = 1/4 from a history built from
//! the earlier stages, so all stages share one LU factorisation (key: step γh, backward Euler,
//! switch states; γh of a ladder step is again a ladder step). The method is L-stable and
//! stiffly accurate (the last stage is the solution, consistent at the step end), of order 4,
//! with an embedded solution of order 3. The error estimate is the difference of the two,
//! filtered by (I − γhJ)⁻¹ (one more homogeneous stage solve; it damps the stiff modes that the
//! embedded solution does not, a near-ideal transformer would otherwise shrink the step to
//! nothing; Hairer & Wanner II, §IV.8). Because the propagated solution is one order above the
//! controlled estimate (local extrapolation), the global error is proportional to rel_tol
//! rather than rel_tol^(2/3), and the steps grow like rel_tol^(−1/4): `rc-step`,
//! `rlc-ringdown` and `cauer-thermal` stay within 2.3·rel_tol for rel_tol 1e-3 … 1e-8 with up to
//! 6 times fewer steps (`benchmarks/xsim/README.md`, "Accuracy at tight tolerances"). A step of
//! length h_max (`dt_max` sets it) keeps the cheaper trapezoidal rule; after a trapezoidal step
//! is rejected for its error, the next [`TRAPEZOIDAL_RETRY_STEPS`] accepted steps of length
//! h_max are SDIRK4 steps too (no alternation between a rejected trapezoidal step and an
//! SDIRK4 step at each return to h_max). The trapezoidal rule stays on every step of a switched
//! circuit: the loss evaluation integrates v·i of the recorded points piecewise linearly
//! ([`SwitchingResult::integrate`]), which together with the trapezoidal rule gives a discrete
//! energy balance that holds step by step; with SDIRK4 steps the dissipated power of two
//! identical periods of a resonant converter differed by up to 2e-5 relative (above the
//! `loss_tol` of shooting). Step, pulse and PWL sources keep the trapezoidal rule too: their
//! jumps and kinks are not breakpoints, and the SDIRK4 stages (first stage at h/4) do not see
//! a jump in the first quarter of a step, nor does the embedded estimate catch it, so the jump
//! moved to the step start (an RC step response 400 × rel_tol off); the trapezoidal error
//! estimate rejects such steps. Runs with SDIRK4 steps integrate the loss powers with the
//! cubic output and Gauss quadrature ([`SwitchingResult::integrate`]), so that the longer
//! steps do not cost loss accuracy. One-step methods need no restart after an event, unlike the
//! multistep BDF of DASSL, and SDIRK4 needs no history beyond the step start.
//!
//! The proposed next step is h·fac with fac = min(2, max(0.2, 0.9·r^(−1/(p+1)))), r the worst
//! ratio and p the order of the estimate (2 for the trapezoidal LTE, 3 for SDIRK4). A rejected
//! step that would need h < `h_min` returns [`Error::StepTooSmall`]. Steps cut short by a
//! breakpoint or an event may be shorter than `h_min`. Sampled output between the points
//! ([`SwitchingResult::interpolate`]) is a local cubic, O(h⁴), so that it does not add the
//! h²/8·|x″| of linear interpolation to the integration error; with a step, pulse or PWL source
//! it stays linear (a cubic across a source jump that is not an event rings: 0.9 A overshoot on
//! a 1 A step).
//!
//! **Factor reuse.** The step matrix depends only on the step length and the switch states,
//! so the step lengths are taken from the ladder h_max·2^(−k/2) (k ≥ 0; even and odd k computed
//! from h_max and h_max/√2 by exact powers of two, so that the step-doubling half step of a
//! ladder step is again one): a rejected step retakes the largest ladder step ≤ h·fac; an
//! accepted step never shrinks h and grows it to the largest ladder step ≤ h·fac (by √2 for
//! fac ≥ √2, i.e. r ≤ 0.26, by 2 for fac = 2). Compared with a continuous h·fac this costs up to
//! √2 more steps where the error limits h and keeps r in about (0.09, 1]. A step on the ladder
//! has the length h exactly (before, every step took the rounded difference of its end points
//! and so a new length); only a step cut at a breakpoint or a located event takes the length
//! to it. The end times are counted on a local clock τ that restarts at every breakpoint,
//! t = t_b + τ: τ + h rounds to the resolution of τ, and the step cut at the next breakpoint
//! takes the remaining (t_next − t_b) − τ, so the integrated time of each interval matches the
//! clock to the rounding of τ, and each period of a periodic run sees the same rounding (the
//! two-period check of shooting reproduces Φ to ~1e-14; with the global clock t + h, the
//! rounding grew with t and moved the second period by ~2e-12). The LTE divided differences
//! take the node distances from the step lengths (`SegmentPoints`). The LU factors of the most
//! recently used (step length, switch states) pairs are kept (`step_map`: at most 64 pairs and
//! 2²¹ stored values), so smooth sections, the step-doubling half
//! steps and the ladder steps that recur in each switch state of a converter reuse them
//! (`benchmarks/xsim`, rel_tol 1e-6: `rc-ladder-1000` 17 factorisations for 1463 steps, before
//! 506 for 1364; `sync-buck` 29 for 20 421 steps, before 3237). The consistent solutions at
//! events keep their assembled system and the factors per (switch states, relaxed loops) the
//! same way. A step cut at a located event has a length that does not come back: its factors stay
//! out of that cache, so that they push no ladder step out of it, and are computed anew in the
//! pivot order of the last such step of the same switch states ([`Lu::refactor`]; at most 8 of them
//! and 2²¹ stored values). In a circuit of linear elements a system that keeps coming back is solved for all its
//! unit inputs once; from then on a step is one product of that matrix with the states, their
//! derivatives and the sources (`step_map`). The runs of one steady-state search share all of this
//! (`RunCache`), so its later periods factorise next to nothing. Counters: [`SwitchingResult::factorizations`] and
//! [`SwitchingResult::linear_solves`]. Keeping h while the proposed change is small, to save
//! LU decompositions, is the step-size strategy of implicit integrators such as RADAU5 (Hairer
//! & Wanner, *Solving ODEs II*, §IV.8).
//!
//! **Period restart.** At every multiple of `t_break` the integration restarts exactly as a run
//! that starts there: gates set, diodes settled from all-off, step h_max, error scale |x|, LTE
//! by step doubling. Each period of a periodic run is then the same function of the state at
//! its start, whatever the step history before it, so the two-period check run of
//! [`super::periodic_steady_state`] reproduces the one-period map Φ that shooting solves (before,
//! the different step sequence after the period boundary moved the second period by up to
//! rel_tol-sized amounts, ~1e-7 relative for resonant tanks, above `ss_tol`). Source: Vlach & Singhal, *Computer
//! Methods for Circuit Analysis and Design*, 2nd ed., ch. 13 (LTE of BE/TR, divided
//! differences); Hairer, Nørsett & Wanner, *Solving ODEs I*, §II.4 (step-size factor).

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use serde::{Deserialize, Serialize};

use super::control::{
    ControlLoop, ControlTrace, ControlledResult, Controller, Input, LoopState, MAX_EVENTS_AT_ONCE,
};
use super::cutset::{dependent_currents, find_cut_laws, find_off_state_laws, is_inductive, CutLaw};
use super::lu::Lu;
use super::sparse::SparseMatrix;
use super::stamp::{alpha, beta, History, MnaSystem, StepMethod};
use super::step_map::{FactorCache, LinearMap, LU_CACHE_ENTRIES, LU_CACHE_MAX_NNZ, MAX_MAP_VALUES};
use super::transformer::{find, union, Magnetics};
use super::{Circuit, ElementKind, NodeId, ReactiveCurve, Waveform};
use crate::{Error, Result};

/// Upper limit of accepted plus rejected steps per [`Circuit::switching_transient`] run.
pub const MAX_SWITCHING_STEPS: usize = 20_000_000;

/// Upper limit of the waveform values one [`Circuit::switching_transient`] run keeps (count of
/// `f64`, 2²⁷ = 1 GiB): recorded points × (time + node voltages + element currents), and for a
/// closed loop samples × (time + inputs + duties). A memory guard: [`MAX_SWITCHING_STEPS`] alone
/// lets a large circuit fill the memory.
pub const MAX_RECORDED_VALUES: usize = 1 << 27;

/// Rounds of a step with non-linear elements that take the segments of the last solution at once,
/// before the boundaries are followed one by one (module docs, "Non-linear inductors and
/// capacitors"; count).
const SEGMENT_JUMPS: usize = 4;

/// Largest distance of the waveform of a non-linear element from the straight line between two
/// points, in units of the tolerance of the local error (module docs, "Non-linear inductors and
/// capacitors"; dimensionless).
const BEND_TOL_RATIO: f64 = 10.0;

/// Maximum number of retakes to locate one diode sign change inside a step.
pub const MAX_EVENT_REFINEMENTS: usize = 6;

/// Round-off of a current of the consistent solve in units of ε·max|i| (dimensionless): the
/// KCL of a node sums a few currents, each rounded to ε relative.
const OFF_CURRENT_ROUNDOFF: f64 = 4.0;

/// Stiff off-state loops (module docs): an inductor or transformer winding whose current can
/// only flow through off-state switches and diodes is integrated with backward Euler when the
/// bound L·G_cut on the time constant of that loop is at most this fraction of
/// [`SwitchingOptions::h_max`] (dimensionless).
pub const STIFF_TIME_CONSTANT_FRACTION: f64 = 1e-3;

/// Most accepted points of the local interpolation polynomial of
/// [`SwitchingResult::interpolate`] (count; degree = count − 1).
pub const INTERPOLATION_POINTS: usize = 4;

/// Largest ratio between a spacing of the points of [`SwitchingResult::interpolate`] and the
/// step that contains the sample time, either way (dimensionless).
pub const INTERPOLATION_SPACING_RATIO: f64 = 8.0;

/// Nodes (on [−1, 1]) and weights of three-point Gauss–Legendre quadrature (Abramowitz &
/// Stegun 25.4.29): ±√(3/5) with 5/9, 0 with 8/9.
const GAUSS3: [(f64, f64); 3] = [
    (-0.774_596_669_241_483_4, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (0.774_596_669_241_483_4, 5.0 / 9.0),
];

/// Stages of the SDIRK4 method (count; module docs, "Step control").
pub const SDIRK_STAGES: usize = 5;

/// Diagonal γ of SDIRK4 (Hairer & Wanner, *Solving ODEs II*, §IV.6, Table 6.5: L-stable,
/// stiffly accurate, order 4, embedded order 3). γ = 1/4, so the stage step γ·h of a ladder
/// step h is again a ladder step.
const SDIRK_GAMMA: f64 = 0.25;

/// Coefficients a_ij (j < i) of SDIRK4 below the diagonal γ (same source). The last row is
/// also the weight vector b (stiffly accurate).
const SDIRK_A: [[f64; SDIRK_STAGES]; SDIRK_STAGES] = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0, 0.0, 0.0],
    [17.0 / 50.0, -1.0 / 25.0, 0.0, 0.0, 0.0],
    [371.0 / 1360.0, -137.0 / 2720.0, 15.0 / 544.0, 0.0, 0.0],
    [25.0 / 24.0, -49.0 / 48.0, 125.0 / 16.0, -85.0 / 12.0, 0.0],
];

/// Stage times c_i = Σ_j a_ij + γ of SDIRK4 (dimensionless, fraction of the step).
const SDIRK_C: [f64; SDIRK_STAGES] = [0.25, 0.75, 11.0 / 20.0, 0.5, 1.0];

/// Weights b̂ of the embedded third-order solution of SDIRK4 (same source).
const SDIRK_B_EMBEDDED: [f64; SDIRK_STAGES] =
    [59.0 / 48.0, -17.0 / 96.0, 225.0 / 32.0, -85.0 / 12.0, 0.0];

/// Accepted SDIRK4 steps of length h_max after which a step of length h_max tries the
/// trapezoidal rule again (module docs, "Step control"; count).
pub const TRAPEZOIDAL_RETRY_STEPS: usize = 8;

/// Pulse-width-modulated gate signal of a [`ElementKind::Switch`] or [`ElementKind::Igbt`].
///
/// Period T = 1/`f_sw`, period start t_p = `phase`·T + k·T. The reference signal is high for the
/// first d_k·T of period k. A normal switch is on during [t_p + `t_dead`, t_p + d_k·T), a
/// `complementary` one during [t_p + d_k·T + `t_dead`, t_p + T): the dead time delays each
/// turn-on edge, so two complementary switches with the same `Pwm` form a phase leg with dead
/// time. Without `sine` the duty is constant, d_k = `duty`; with `sine` it is regular-sampled
/// sine PWM, d_k = `duty` + a·sin(2π·f_m·(t_p + T/2) + φ) ([`SineModulation`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pwm {
    /// Switching (carrier) frequency f_sw in Hz (finite, > 0).
    pub f_sw: f64,
    /// Duty cycle D of the reference signal (dimensionless, 0 < D < 1); the mean duty with
    /// `sine`.
    pub duty: f64,
    /// Start of the period as a fraction of T (dimensionless, 0 ≤ phase < 1).
    pub phase: f64,
    /// Dead time in s (0, or in [1e-6·T, shortest on-time)): delay of each turn-on edge.
    pub t_dead: f64,
    /// Inverted (low-side) signal.
    pub complementary: bool,
    /// Sinusoidal modulation of the duty cycle (sine PWM), `None` for a constant duty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sine: Option<SineModulation>,
}

/// Sinusoidal duty modulation of a [`Pwm`]: in the carrier period starting at t_p the duty is
/// d = D + `amplitude`·sin(2π·`f_m`·(t_p + T/2) + `angle`), sampled once per period at its
/// centre and held. The pulses stay left-aligned (on from the period start, like every
/// [`Pwm`]), so this is a regular-sampling variant with asymmetric pulses, not the symmetric
/// regular sampling with centred pulses of Holmes & Lipo, *Pulse Width Modulation for Power
/// Converters*, IEEE Press 2003, §3.6. The period average of the leg voltage still follows the
/// sampled sine, so a phase leg with D = 1/2 and `amplitude` = m/2 gives the fundamental
/// m·V_dc/2 of sine PWM in the linear range (f_sw ≫ f_m); the left alignment shifts each
/// pulse's volt-second centroid by (1 − d)·T/2 and so adds low-order current distortion of
/// the order ω·T_s that centred pulses would not have.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SineModulation {
    /// Duty amplitude a (dimensionless, finite, ≥ 0, D ± a inside (0, 1)).
    pub amplitude: f64,
    /// Modulation (output) frequency f_m in Hz (finite, > 0).
    pub f_m: f64,
    /// Phase angle φ of the modulation in rad (finite).
    pub angle: f64,
}

impl Pwm {
    /// Non-complementary PWM without dead time: on for D·T from the period start.
    pub fn new(f_sw: f64, duty: f64) -> Self {
        Self {
            f_sw,
            duty,
            phase: 0.0,
            t_dead: 0.0,
            complementary: false,
            sine: None,
        }
    }

    /// Sine PWM of a phase leg: carrier `f_sw` (Hz), modulation index `m` (dimensionless,
    /// 0 ≤ m < 1), output frequency `f_out` (Hz) and phase `angle` (rad):
    /// d_k = (1 + m·sin(2π·f_out·t_c + angle))/2 at the period centres t_c.
    pub fn sine(f_sw: f64, m: f64, f_out: f64, angle: f64) -> Self {
        Self {
            sine: Some(SineModulation {
                amplitude: 0.5 * m,
                f_m: f_out,
                angle,
            }),
            ..Self::new(f_sw, 0.5)
        }
    }

    /// The same signal inverted (complementary switch of a phase leg).
    pub fn complement(&self) -> Self {
        Self {
            complementary: !self.complementary,
            ..self.clone()
        }
    }

    /// Period T = 1/f_sw in s.
    pub fn period(&self) -> f64 {
        1.0 / self.f_sw
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self, name: &str) -> Result<()> {
        let bad = |m: &str| Err(Error::InvalidParameter(format!("{name}.gate.{m}")));
        if !(self.f_sw.is_finite() && self.f_sw > 0.0) {
            return bad("f_sw must be finite and > 0 Hz");
        }
        if !(self.duty > 0.0 && self.duty < 1.0) {
            return bad("duty must be in (0, 1)");
        }
        if !(self.phase >= 0.0 && self.phase < 1.0) {
            return bad("phase must be in [0, 1)");
        }
        let a = match &self.sine {
            None => 0.0,
            Some(s) => {
                if !(s.f_m.is_finite() && s.f_m > 0.0 && s.angle.is_finite()) {
                    return bad("sine: f_m must be finite and > 0 Hz, angle finite (rad)");
                }
                if !(s.amplitude.is_finite()
                    && s.amplitude >= 0.0
                    && self.duty - s.amplitude > 0.0
                    && self.duty + s.amplitude < 1.0)
                {
                    return bad("sine.amplitude must be >= 0 with duty ± amplitude in (0, 1)");
                }
                s.amplitude
            }
        };
        let t = self.period();
        let on_time = if self.complementary {
            (1.0 - self.duty - a) * t
        } else {
            (self.duty - a) * t
        };
        let td = self.t_dead;
        if !(td == 0.0 || (td >= 1e-6 * t && td < on_time)) {
            return bad("t_dead must be 0 or in [1e-6·T, shortest on-time) s");
        }
        Ok(())
    }

    /// Duty cycle (dimensionless) of the carrier period starting at `t_p` (s).
    fn duty_at(&self, t_p: f64) -> f64 {
        match &self.sine {
            None => self.duty,
            Some(s) => {
                let t_c = t_p + 0.5 * self.period();
                self.duty + s.amplitude * (std::f64::consts::TAU * s.f_m * t_c + s.angle).sin()
            }
        }
    }

    /// (turn-on, turn-off) offsets in s within the period starting at `t_p` (s); the
    /// on-interval is cyclic (complementary: off at the next period start, offset 0).
    pub(super) fn offsets(&self, t_p: f64) -> (f64, f64) {
        let t = self.period();
        let d = self.duty_at(t_p);
        if self.complementary {
            (d * t + self.t_dead, 0.0)
        } else {
            (self.t_dead, d * t)
        }
    }

    /// Gate state at time `t` (s): true while on.
    pub fn is_on(&self, t: f64) -> bool {
        let period = self.period();
        let k = ((t - self.phase * period) / period).floor();
        let t_p = self.phase * period + k * period;
        let rel = (t - t_p).clamp(0.0, period);
        let (on, off) = self.offsets(t_p);
        if on < off {
            rel >= on && rel < off
        } else {
            rel >= on || rel < off
        }
    }

    /// The first gate edge strictly after `t` (s), more than 1e-9·T later.
    pub fn next_edge(&self, t: f64) -> f64 {
        let period = self.period();
        let t_0 = self.phase * period;
        let k = ((t - t_0) / period).floor() - 1.0;
        let mut best = f64::INFINITY;
        for dk in 0..4 {
            let t_p = t_0 + (k + dk as f64) * period;
            let (on, off) = self.offsets(t_p);
            for o in [on, off] {
                let e = t_p + o;
                if e > t + 1e-9 * period && e < best {
                    best = e;
                }
            }
        }
        best
    }
}

/// The waveforms a run keeps ([`Circuit::switching_transient_recorded`]): of a large circuit or a
/// long run usually only a few are needed, and storing the others costs time and memory. The
/// integration does not depend on it.
///
/// ```
/// use jouleon_core::circuit::{Circuit, Control, NodeId, Recording, SwitchingOptions, Waveform};
///
/// let mut c = Circuit::new();
/// let [a, b] = ["a", "b"].map(|n| c.add_node(n));
/// c.voltage_source("V", a, NodeId::GROUND, Waveform::Dc { value: 1.0 })
///     .resistor("R", a, b, 1e3)
///     .capacitor("C", b, NodeId::GROUND, 1e-6, 0.0);
/// let only_v_c = Recording::none().voltage(b);
/// let o = SwitchingOptions::new(1e-3, 1e-5);
/// let r = c.switching_transient_recorded(&o, None, &only_v_c, &mut |_| Control::Continue)?;
/// assert_eq!(r.voltage(b).len(), r.times.len());
/// assert!(r.current(&c, "R").is_none());
/// # Ok::<(), jouleon_core::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Recording {
    /// Nodes other than ground (index k = `NodeId(k + 1)`), ascending.
    nodes: BTreeSet<usize>,
    /// Element indices, ascending.
    elements: BTreeSet<usize>,
}

impl Recording {
    /// No waveforms: only the time points, the events, the final state and the counters.
    pub fn none() -> Self {
        Self::default()
    }

    /// Adds the voltage of node `n` (ground needs no recording).
    #[must_use]
    pub fn voltage(mut self, n: NodeId) -> Self {
        self.nodes.extend(n.0.checked_sub(1));
        self
    }

    /// Adds the current of element `j` (index into [`Circuit::elements`]) and, of a switch, diode or
    /// IGBT, its state.
    #[must_use]
    pub fn current(mut self, j: usize) -> Self {
        self.elements.insert(j);
        self
    }

    /// Every waveform of `c`, as the other runs keep them.
    fn all(c: &Circuit) -> Self {
        Self {
            nodes: (0..c.node_count()).collect(),
            elements: (0..c.elements.len()).collect(),
        }
    }

    /// Errors: [`Error::InvalidParameter`] for a node or an element that `c` does not have.
    fn validate(&self, c: &Circuit) -> Result<()> {
        let (n, ne) = (c.node_count(), c.elements.len());
        if let Some(k) = self.nodes.last().filter(|&&k| k >= n) {
            return Err(Error::InvalidParameter(format!(
                "recording: no node {} ({n} nodes)",
                k + 1
            )));
        }
        if let Some(j) = self.elements.last().filter(|&&j| j >= ne) {
            return Err(Error::InvalidParameter(format!(
                "recording: no element with index {j} ({ne} elements)"
            )));
        }
        Ok(())
    }
}

/// Settings of [`Circuit::switching_transient`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwitchingOptions {
    /// Start time in s (finite). The gate signals are evaluated in absolute time.
    pub t_start: f64,
    /// End time in s (finite, > `t_start`).
    pub t_stop: f64,
    /// Largest step in s (finite, > 0).
    pub h_max: f64,
    /// Smallest step the error control may ask for, in s (finite, 0 < h_min ≤ h_max).
    pub h_min: f64,
    /// Relative LTE tolerance (dimensionless, finite, > 0).
    pub rel_tol: f64,
    /// Absolute LTE tolerance and switching hysteresis, in V for capacitor voltages and diode
    /// voltages, in A for inductor and diode currents (finite, > 0).
    pub abs_tol: f64,
    /// Waveforms and events are stored only for t ≥ `record_from` (s); earlier points are
    /// integrated but not kept (long brute-force runs to a periodic steady state).
    pub record_from: f64,
    /// Extra breakpoint period in s (finite, > 0, or +∞ for none): every multiple k·`t_break`
    /// inside (t_start, t_stop) is hit exactly by a step, like a gate edge, and the integration
    /// restarts there as a run that starts at that instant (module docs, period restart).
    /// [`super::periodic_steady_state`] sets the steady-state period, so that the state at each
    /// period boundary is a computed point and not an interpolation, and every period is
    /// integrated like the first.
    #[serde(default = "no_break")]
    pub t_break: f64,
}

fn no_break() -> f64 {
    f64::INFINITY
}

impl SwitchingOptions {
    /// Options from `t_start` = 0 to `t_stop` (s) with largest step `h_max` (s):
    /// h_min = 1e-9·h_max, rel_tol = 1e-4, abs_tol = 1e-9, everything recorded.
    pub fn new(t_stop: f64, h_max: f64) -> Self {
        Self {
            t_start: 0.0,
            t_stop,
            h_max,
            h_min: 1e-9 * h_max,
            rel_tol: 1e-4,
            abs_tol: 1e-9,
            record_from: f64::NEG_INFINITY,
            t_break: f64::INFINITY,
        }
    }

    /// Checks the ranges documented on the fields ([`Error::InvalidParameter`]).
    pub fn validate(&self) -> Result<()> {
        let ok = self.t_start.is_finite()
            && self.t_stop.is_finite()
            && self.t_stop > self.t_start
            && self.h_max.is_finite()
            && self.h_max > 0.0
            && self.h_min > 0.0
            && self.h_min <= self.h_max
            && self.rel_tol.is_finite()
            && self.rel_tol > 0.0
            && self.abs_tol.is_finite()
            && self.abs_tol > 0.0
            && !self.record_from.is_nan()
            && self.t_break > 0.0;
        if ok {
            Ok(())
        } else {
            Err(Error::InvalidParameter(format!(
                "switching options {self:?}: need finite t_start < t_stop (s), \
                 0 < h_min <= h_max (s), rel_tol > 0, abs_tol > 0, t_break > 0 (s)"
            )))
        }
    }
}

/// A state change of a switch or diode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchingEvent {
    /// Event time in s.
    pub t: f64,
    /// Index of the element in [`Circuit::elements`].
    pub element: usize,
    /// New state: true = turned on.
    pub on: bool,
    /// Commutated on-state current in A (a → b): right after a turn-on, right before a
    /// turn-off.
    pub current: f64,
    /// Off-state voltage v_a − v_b in V: right before a turn-on, right after a turn-off (a
    /// blocking diode has a negative value).
    pub voltage: f64,
}

/// Waveforms of [`Circuit::switching_transient`] on the accepted time points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwitchingResult {
    /// Time points in s, non-decreasing. An event time appears twice: left limit, then right
    /// limit.
    pub times: Vec<f64>,
    /// `node_voltages[j][k]`: voltage (V) of `NodeId(j + 1)` at `times[k]`; empty when a
    /// [`Recording`] leaves it out.
    pub node_voltages: Vec<Vec<f64>>,
    /// `element_currents[j][k]`: current (A) of element j (a → b) at `times[k]`; empty when a
    /// [`Recording`] leaves it out.
    pub element_currents: Vec<Vec<f64>>,
    /// `on_states[j][k]`: state of switch/diode j on the segment (`times[k−1]`, `times[k]`]
    /// (for k = 0 the start state); empty for other elements and when a [`Recording`] leaves the
    /// current of j out.
    pub on_states: Vec<Vec<bool>>,
    /// State changes in time order.
    pub events: Vec<SwitchingEvent>,
    /// Element indices of the state variables: capacitors, inductors and transformer windings
    /// in element order.
    pub state_elements: Vec<usize>,
    /// State at `t_stop`: capacitor voltage (V) or inductor or winding current (A) per
    /// `state_elements`.
    /// Pass it as `x0` to continue from `t_stop` (e.g. one period of a shooting method).
    pub final_state: Vec<f64>,
    /// Number of accepted steps.
    pub steps_accepted: usize,
    /// Number of rejected steps (LTE or event location).
    pub steps_rejected: usize,
    /// Steps, accepted and rejected, taken with SDIRK4 (count; module docs, "Step control"):
    /// [`SDIRK_STAGES`] + 1 linear solves each (the stages and the error filter) with one
    /// factorisation of step γ·h. The others are
    /// trapezoidal steps (one solve, three for the step doubling after an event).
    #[serde(default)]
    pub steps_sdirk: usize,
    /// Every independent source is [`super::Waveform::is_smooth`] (DC or sine): the waveforms are
    /// smooth between the recorded events, and [`Self::interpolate`] uses the local cubic.
    /// False: a step, pulse or PWL source may jump or kink between points, and
    /// [`Self::interpolate`] is linear like [`Self::value_at`].
    #[serde(default)]
    pub smooth_sources: bool,
    /// Number of diode events applied after [`MAX_EVENT_REFINEMENTS`] retakes without the
    /// sign change being located (the state changed at the end of the last retaken step, up
    /// to that step late). 0 in a well-resolved run.
    pub late_events: usize,
    /// The capacitor voltages at the start violated the voltage law of a capacitor loop and
    /// were replaced by the redistributed ones (module docs, "Capacitor loops"); the first
    /// recorded point is the state after it.
    #[serde(default)]
    pub start_redistributed: bool,
    /// The `abs_tol` of the run (V or A): switching hysteresis, also the threshold below
    /// which an event current or voltage counts as zero in [`super::losses`].
    pub abs_tol: f64,
    /// LU factorisations of the run (count): step systems (one per step length and switch
    /// state that is not in the factor cache, module docs "Factor reuse") and the consistent
    /// solutions at the start and at events.
    #[serde(default)]
    pub factorizations: usize,
    /// Linear solves with stored LU factors (forward and back substitution, count), step and
    /// consistent systems together.
    #[serde(default)]
    pub linear_solves: usize,
    /// Unknowns of the step MNA system (count): node voltages plus branch currents.
    #[serde(default)]
    pub matrix_dim: usize,
    /// Largest number of stored entries of the LU factors L and U of a step system (count):
    /// the fill of the sparse factorisation, n² for a dense one (small systems).
    #[serde(default)]
    pub nnz_lu: usize,
}

impl SwitchingResult {
    /// Every waveform of `c` was recorded.
    ///
    /// Errors: [`Error::InvalidParameter`] naming `what` needs them, for a result of another circuit
    /// or of a run with a [`Recording`] that leaves some out.
    pub(crate) fn require_all(&self, c: &Circuit, what: &str) -> Result<()> {
        let complete = |w: &[Vec<f64>], n| w.len() == n && w.iter().all(|w| self.has(w));
        if complete(&self.node_voltages, c.node_count())
            && complete(&self.element_currents, c.elements.len())
        {
            return Ok(());
        }
        Err(Error::InvalidParameter(format!(
            "{what}: the result does not belong to this circuit or not all of its waveforms were \
             recorded"
        )))
    }

    /// `w` has a value for every time point.
    fn has(&self, w: &[f64]) -> bool {
        w.len() == self.times.len()
    }

    /// Voltage waveform (V) of node `n` against ground; empty when it was not recorded
    /// ([`Recording`]).
    pub fn voltage(&self, n: NodeId) -> Vec<f64> {
        match n.0.checked_sub(1) {
            Some(k) => self.node_voltages[k].clone(),
            None => vec![0.0; self.times.len()],
        }
    }

    /// Voltage waveform v_a − v_b (V) of element `j` of `c`; empty when one of the two node voltages
    /// was not recorded ([`Recording`]).
    pub fn element_voltage(&self, c: &Circuit, j: usize) -> Vec<f64> {
        let e = &c.elements[j];
        match (e.a.0.checked_sub(1), e.b.0.checked_sub(1)) {
            (Some(a), Some(b)) => self.node_voltages[a]
                .iter()
                .zip(&self.node_voltages[b])
                .map(|(&x, &y)| x - y)
                .collect(),
            (Some(a), None) => self.node_voltages[a].clone(),
            (None, Some(b)) => self.node_voltages[b].iter().map(|&y| -y).collect(),
            (None, None) => vec![0.0; self.times.len()],
        }
    }

    /// Current waveform (A) of the element called `name` in `c`; `None` when there is no such element
    /// or its current was not recorded ([`Recording`]).
    pub fn current<'a>(&'a self, c: &Circuit, name: &str) -> Option<&'a [f64]> {
        let j = c.elements.iter().position(|e| e.name == name)?;
        Some(self.element_currents[j].as_slice()).filter(|w| self.has(w))
    }

    /// ∫ u·w dt over [t_a, t_b] (s) for waveforms `u`, `w` on [`Self::times`], both linear
    /// between points: per segment (s₁ − s₀)/6·(2u₀w₀ + u₀w₁ + u₁w₀ + 2u₁w₁) (exact for
    /// piecewise-linear waveforms; with the trapezoidal rule it matches the integration step by
    /// step). A run with SDIRK4 steps ([`Self::steps_sdirk`] > 0, a circuit without switches)
    /// takes longer steps, over which the linear quadrature would lose about (ωh)²/6: there
    /// u and w are the local cubics of [`Self::interpolate`] and each segment is integrated by
    /// three-point Gauss–Legendre quadrature (exact for polynomials up to degree 5; Abramowitz
    /// & Stegun 25.4.29). Pass `w` = `None` for ∫ u dt. Unit: that of u·w times s.
    pub fn integrate(&self, u: &[f64], w: Option<&[f64]>, t_a: f64, t_b: f64) -> f64 {
        self.integrate_where(u, w, t_a, t_b, |_| true)
    }

    /// Average power (1/T)·∫ v·i dt over [t_a, t_b] (s), T = t_b − t_a, of element `element`
    /// (index into `c.elements`) in W, v = v_a − v_b and i from a to b (positive = absorbed);
    /// the integral is [`Self::integrate`]. The one place where the integral is divided by
    /// the span, so that a zero or negative span is an error instead of an inf/NaN.
    ///
    /// Errors: [`Error::InvalidParameter`] for an element index outside `c.elements` or the
    /// recorded waveforms or one whose voltage or current was not recorded ([`Recording`]), for
    /// non-finite times or t_b ≤ t_a; [`Error::NonFinite`] for an overflow of the integral.
    pub fn average_power(&self, c: &Circuit, element: usize, t_a: f64, t_b: f64) -> Result<f64> {
        if element >= c.elements.len() || element >= self.element_currents.len() {
            return Err(Error::InvalidParameter(format!(
                "element index {element} out of range ({} elements)",
                c.elements.len().min(self.element_currents.len())
            )));
        }
        if !(t_a.is_finite() && t_b.is_finite() && t_b > t_a) {
            return Err(Error::InvalidParameter(format!(
                "average power window [{t_a}, {t_b}] s needs finite t_b > t_a"
            )));
        }
        let (v, i) = (
            self.element_voltage(c, element),
            &self.element_currents[element],
        );
        if !(self.has(&v) && self.has(i)) {
            return Err(Error::InvalidParameter(format!(
                "average power of element {}: its voltage or current was not recorded",
                c.elements[element].name
            )));
        }
        let p = self.integrate(&v, Some(i), t_a, t_b) / (t_b - t_a);
        if p.is_finite() {
            Ok(p)
        } else {
            Err(Error::NonFinite(format!(
                "average power of element {}",
                c.elements[element].name
            )))
        }
    }

    /// Like [`Self::integrate`], only over the segments k (ending at `times[k]`) where
    /// `keep(k)` is true.
    pub(crate) fn integrate_where(
        &self,
        u: &[f64],
        w: Option<&[f64]>,
        t_a: f64,
        t_b: f64,
        keep: impl Fn(usize) -> bool,
    ) -> f64 {
        let t = &self.times;
        if t.len() < 2 || t_a.is_nan() || t_b.is_nan() || t_b <= t_a {
            return 0.0;
        }
        let start = t.partition_point(|&s| s < t_a).max(1);
        let cubic = self.cubic_between_points();
        let mut sum = 0.0;
        if cubic {
            for k in start..t.len() {
                let (t0, t1) = (t[k - 1], t[k]);
                if t0 >= t_b {
                    break;
                }
                let (s0, s1) = (t0.max(t_a), t1.min(t_b));
                if s1 <= s0 || !keep(k) {
                    continue;
                }
                let (mid, half) = (0.5 * (s0 + s1), 0.5 * (s1 - s0));
                for (x, wg) in GAUSS3 {
                    let s = mid + half * x;
                    let uw = self.interpolate_from(u, s, k)
                        * w.map_or(1.0, |w| self.interpolate_from(w, s, k));
                    sum += half * wg * uw;
                }
            }
            return sum;
        }
        match w {
            Some(w) => {
                for k in start..t.len() {
                    let (t0, t1) = (t[k - 1], t[k]);
                    if t0 >= t_b {
                        break;
                    }
                    let (s0, s1) = (t0.max(t_a), t1.min(t_b));
                    if s1 <= s0 || !keep(k) {
                        continue;
                    }
                    let (u0, u1, w0, w1) = if t0 >= t_a && t1 <= t_b {
                        (u[k - 1], u[k], w[k - 1], w[k])
                    } else {
                        let inv_dt = 1.0 / (t1 - t0);
                        let f0 = (s0 - t0) * inv_dt;
                        let f1 = (s1 - t0) * inv_dt;
                        let du = u[k] - u[k - 1];
                        let dw = w[k] - w[k - 1];
                        (
                            u[k - 1] + du * f0,
                            u[k - 1] + du * f1,
                            w[k - 1] + dw * f0,
                            w[k - 1] + dw * f1,
                        )
                    };
                    sum += (s1 - s0) / 6.0 * (2.0 * u0 * w0 + u0 * w1 + u1 * w0 + 2.0 * u1 * w1);
                }
            }
            None => {
                for k in start..t.len() {
                    let (t0, t1) = (t[k - 1], t[k]);
                    if t0 >= t_b {
                        break;
                    }
                    let (s0, s1) = (t0.max(t_a), t1.min(t_b));
                    if s1 <= s0 || !keep(k) {
                        continue;
                    }
                    let (u0, u1) = if t0 >= t_a && t1 <= t_b {
                        (u[k - 1], u[k])
                    } else {
                        let inv_dt = 1.0 / (t1 - t0);
                        let du = u[k] - u[k - 1];
                        (
                            u[k - 1] + du * ((s0 - t0) * inv_dt),
                            u[k - 1] + du * ((s1 - t0) * inv_dt),
                        )
                    };
                    sum += (s1 - s0) * 0.5 * (u0 + u1);
                }
            }
        }
        sum
    }

    /// True for a run with SDIRK4 steps and smooth sources ([`Self::steps_sdirk`] > 0 and
    /// [`Self::smooth_sources`]): the waveforms between the accepted points follow the local
    /// cubic of [`Self::interpolate`], and the post-processing (loss quadrature, window ends,
    /// core-loss flux) uses it instead of the linear interpolation.
    pub(crate) fn cubic_between_points(&self) -> bool {
        self.steps_sdirk > 0 && self.smooth_sources
    }

    /// Value of waveform `y` at a window end `t` (s) consistent with [`Self::integrate`]: the
    /// cubic of [`Self::interpolate`] in a run with SDIRK4 steps, else linear
    /// ([`Self::value_at`]). Used for the stored energies of the power balance.
    pub(crate) fn value_for_balance(&self, y: &[f64], t: f64) -> f64 {
        if self.cubic_between_points() {
            self.interpolate(y, t)
        } else {
            self.value_at(y, t)
        }
    }

    /// Value of waveform `y` at time `t` (s) by local polynomial interpolation: the Lagrange
    /// polynomial through up to [`INTERPOLATION_POINTS`] accepted points around `t` (cubic,
    /// interpolation error O(h⁴) for a smooth waveform, against h²/8·|y″| of
    /// [`Self::value_at`]; measured in `benchmarks/xsim/README.md`, "Accuracy at tight
    /// tolerances": at most 3.2 × rel_tol on the case grids where linear interpolation gave up
    /// to 10⁴ × rel_tol, and lower than degree 5, which overshoots across the growing steps
    /// after a fast transient). The points are taken alternately on the side nearer to `t` and only
    /// from the segment between two events that contains `t` (an event time appears twice and
    /// bounds the segment: the waveform is smooth inside one and may jump at its ends); a point
    /// is taken only while each spacing stays within a factor [`INTERPOLATION_SPACING_RATIO`] of
    /// the step that contains `t`, so a cluster of short steps (event location) cannot amplify
    /// its round-off. With two points it is the linear interpolation of [`Self::value_at`].
    /// Right limit at an event time; clamped to the first/last point outside the range.
    /// Unit: that of `y`. Source: Lagrange form of the interpolation polynomial (Hairer, Nørsett
    /// & Wanner I, §II.6 on dense output).
    pub fn interpolate(&self, y: &[f64], t: f64) -> f64 {
        let k = self.times.partition_point(|&s| s <= t);
        self.interpolate_from(y, t, k)
    }

    /// [`Self::interpolate`] at every time of `times` (s). Non-decreasing times are found by a
    /// running index instead of a search per time (sampled output on a grid).
    pub fn interpolate_all(&self, y: &[f64], times: &[f64]) -> Vec<f64> {
        let ts = &self.times;
        let n = ts.len();
        let mut k = 0;
        let mut last = f64::NEG_INFINITY;
        struct LagrangeCache {
            a: usize,
            b: usize,
            k: usize,
            t0: f64,
            us: [f64; 4],
            inv: [f64; 4],
        }
        // Cached Lagrange denominator reciprocals for the last stencil `(a, b, k)`.
        let mut cached: Option<LagrangeCache> = None;
        let mut out = Vec::with_capacity(times.len());
        for &t in times {
            if t >= last {
                while k < n && ts[k] <= t {
                    k += 1;
                }
            } else {
                k = ts.partition_point(|&s| s <= t);
            }
            last = t;
            if k == 0 {
                out.push(y[0]);
                continue;
            }
            if k == n {
                out.push(y[n - 1]);
                continue;
            }
            if !self.smooth_sources {
                let (t0, t1) = (ts[k - 1], ts[k]);
                out.push(y[k - 1] + (y[k] - y[k - 1]) * (t - t0) / (t1 - t0));
                continue;
            }
            let (a, b) = self.stencil_bounds(t, k);
            let m = b - a + 1;
            if m == 2 {
                let (t0, t1) = (ts[a], ts[b]);
                out.push(y[a] + (y[b] - y[a]) * (t - t0) / (t1 - t0));
                continue;
            }
            let c = match cached {
                Some(ref c) if c.a == a && c.b == b && c.k == k => c,
                _ => {
                    let (t0, us, inv) = lagrange_stencil(ts, a, b, k);
                    cached.insert(LagrangeCache {
                        a,
                        b,
                        k,
                        t0,
                        us,
                        inv,
                    })
                }
            };
            out.push(eval_lagrange(y, a, m, t - c.t0, &c.us, &c.inv));
        }
        out
    }

    /// Stencil index range `(a, b)` (inclusive) around `t` in step `[k - 1, k]`.
    #[inline]
    fn stencil_bounds(&self, t: f64, k: usize) -> (usize, usize) {
        let ts = &self.times;
        let n = ts.len();
        let h0 = ts[k] - ts[k - 1];
        let min_g = h0 / INTERPOLATION_SPACING_RATIO;
        let max_g = h0 * INTERPOLATION_SPACING_RATIO;
        let ok_gap = |g: f64| g > 0.0 && g >= min_g && g <= max_g;
        let (mut a, mut b) = (k - 1, k);
        while b - a + 1 < INTERPOLATION_POINTS {
            let left = (a > 0 && ok_gap(ts[a] - ts[a - 1])).then(|| a - 1);
            let right = (b + 1 < n && ok_gap(ts[b + 1] - ts[b])).then_some(b + 1);
            match (left, right) {
                (Some(l), Some(r)) => {
                    if t - ts[l] <= ts[r] - t {
                        a = l;
                    } else {
                        b = r;
                    }
                }
                (Some(l), None) => a = l,
                (None, Some(r)) => b = r,
                (None, None) => break,
            }
        }
        (a, b)
    }

    /// [`Self::interpolate`] with k = the number of points at or before `t`.
    fn interpolate_from(&self, y: &[f64], t: f64, k: usize) -> f64 {
        let ts = &self.times;
        let n = ts.len();
        if k == 0 {
            return y[0];
        }
        if k == n {
            return y[n - 1];
        }
        if !self.smooth_sources {
            let (t0, t1) = (ts[k - 1], ts[k]);
            return y[k - 1] + (y[k] - y[k - 1]) * (t - t0) / (t1 - t0);
        }
        let (a, b) = self.stencil_bounds(t, k);
        let m = b - a + 1;
        if m == 2 {
            let (t0, t1) = (ts[a], ts[b]);
            return y[a] + (y[b] - y[a]) * (t - t0) / (t1 - t0);
        }
        let (t0, us, inv) = lagrange_stencil(ts, a, b, k);
        eval_lagrange(y, a, m, t - t0, &us, &inv)
    }

    /// Value of waveform `y` at time `t` (s), linear between points; the right limit at an
    /// event time; clamped to the first/last point outside the range. [`Self::interpolate`] is
    /// the higher-order interpolation for sampled output.
    pub fn value_at(&self, y: &[f64], t: f64) -> f64 {
        let ts = &self.times;
        let k = ts.partition_point(|&s| s <= t);
        if k == 0 {
            return y[0];
        }
        if k == ts.len() {
            return y[k - 1];
        }
        let (t0, t1) = (ts[k - 1], ts[k]);
        y[k - 1] + (y[k] - y[k - 1]) * (t - t0) / (t1 - t0)
    }
}

/// Precomputes the relative stencil times `us` (shifted by `t0 = ts[k - 1]`) and inverse
/// denominator products for 3- or 4-point Lagrange interpolation on `ts[a..=b]`.
#[inline]
fn lagrange_stencil(ts: &[f64], a: usize, b: usize, k: usize) -> (f64, [f64; 4], [f64; 4]) {
    const _: () = assert!(INTERPOLATION_POINTS == 4);
    let t0 = ts[k - 1];
    let m = b - a + 1;
    let mut us = [0.0; 4];
    let mut inv = [0.0; 4];
    for i in 0..m {
        us[i] = ts[a + i] - t0;
    }
    if m == 4 {
        let [u0, u1, u2, u3] = us;
        inv[0] = 1.0 / ((u0 - u1) * (u0 - u2) * (u0 - u3));
        inv[1] = 1.0 / ((u1 - u0) * (u1 - u2) * (u1 - u3));
        inv[2] = 1.0 / ((u2 - u0) * (u2 - u1) * (u2 - u3));
        inv[3] = 1.0 / ((u3 - u0) * (u3 - u1) * (u3 - u2));
    } else if m == 3 {
        let (u0, u1, u2) = (us[0], us[1], us[2]);
        inv[0] = 1.0 / ((u0 - u1) * (u0 - u2));
        inv[1] = 1.0 / ((u1 - u0) * (u1 - u2));
        inv[2] = 1.0 / ((u2 - u0) * (u2 - u1));
    }
    (t0, us, inv)
}

/// Evaluates the 3- or 4-point Lagrange polynomial at relative offset `u` using precomputed
/// denominator reciprocals `inv` (zero divisions).
#[inline]
fn eval_lagrange(y: &[f64], a: usize, m: usize, u: f64, us: &[f64; 4], inv: &[f64; 4]) -> f64 {
    if m == 4 {
        let d0 = u - us[0];
        let d1 = u - us[1];
        let d2 = u - us[2];
        let d3 = u - us[3];
        let w0 = d1 * d2 * d3 * inv[0];
        let w1 = d0 * d2 * d3 * inv[1];
        let w2 = d0 * d1 * d3 * inv[2];
        let w3 = d0 * d1 * d2 * inv[3];
        w0 * y[a] + w1 * y[a + 1] + w2 * y[a + 2] + w3 * y[a + 3]
    } else {
        let d0 = u - us[0];
        let d1 = u - us[1];
        let d2 = u - us[2];
        let w0 = d1 * d2 * inv[0];
        let w1 = d0 * d2 * inv[1];
        let w2 = d0 * d1 * inv[2];
        w0 * y[a] + w1 * y[a + 1] + w2 * y[a + 2]
    }
}

/// Packs the first 64 switch states into a bitmask for O(1) factor-cache key comparisons.
#[inline]
fn pack_switch_mask(on: &[bool]) -> u64 {
    let mut mask = 0u64;
    for (j, &b) in on.iter().take(64).enumerate() {
        if b {
            mask |= 1u64 << j;
        }
    }
    mask
}

/// Compact switch-state key: inline `u64` bitmask for the first 64 elements, heap overflow only
/// for circuits with more than 64 elements.
struct SwitchKey {
    mask: u64,
    extra: Vec<bool>,
}

impl SwitchKey {
    fn from_slice(on: &[bool], mask: u64) -> Self {
        let extra = if on.len() > 64 {
            on[64..].to_vec()
        } else {
            Vec::new()
        };
        Self { mask, extra }
    }

    #[inline]
    fn matches(&self, on: &[bool], mask: u64) -> bool {
        if self.mask != mask {
            return false;
        }
        if on.len() <= 64 {
            self.extra.is_empty()
        } else {
            on[64..] == self.extra
        }
    }
}

/// Node voltages (V) and element currents (A) at one instant.
#[derive(Debug, Clone)]
struct Sol {
    /// The voltages of the nodes 1, 2, …, then the currents of the elements.
    values: Vec<f64>,
    n_nodes: usize,
}

impl Sol {
    fn new(n_nodes: usize, elements: usize) -> Self {
        Self {
            values: vec![0.0; n_nodes + elements],
            n_nodes,
        }
    }

    /// Node voltages (V).
    fn v(&self) -> &[f64] {
        &self.values[..self.n_nodes]
    }

    /// Element currents (A).
    fn i(&self) -> &[f64] {
        &self.values[self.n_nodes..]
    }

    fn volt(&self, n: NodeId) -> f64 {
        n.0.checked_sub(1).map_or(0.0, |k| self.values[k])
    }
}

/// Solution at the end of a step, and the states x and y = k·dx/dt there. The step loop writes every
/// step into the same few of them.
#[derive(Debug, Clone)]
struct StepEnd {
    sol: Sol,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl StepEnd {
    fn new(eng: &Engine) -> Self {
        Self {
            sol: Sol::new(eng.n_nodes, eng.c.elements.len()),
            x: vec![0.0; eng.states.len()],
            y: vec![0.0; eng.states.len()],
        }
    }
}

/// What a step does, apart from its length and history ([`Engine::step`]).
#[derive(Clone, Copy)]
struct StepRule<'a> {
    /// Switch states.
    on: &'a [bool],
    /// Packed bitmask of the first 64 entries of `on`.
    on_mask: u64,
    /// Elements with backward Euler: the stiff off-state loops of `on` (module docs).
    stiff: &'a [bool],
    /// True if any entry of `stiff` is true.
    has_stiff: bool,
    /// Rule of the other elements: trapezoidal, or backward Euler for an SDIRK stage.
    method: StepMethod,
    drive: Drive,
    /// False for one-off event-refinement steps whose step length will not recur, so they reuse
    /// the scratch refactor pool instead of evicting ladder entries from [`FactorCache`].
    cacheable: bool,
    /// True when the caller only reads `end.x` (intermediate SDIRK stages and error filter): skips
    /// computing element currents and `end.y`.
    states_only: bool,
}

impl StepRule<'_> {
    #[inline]
    fn method_of(&self, j: usize) -> StepMethod {
        if self.has_stiff && self.stiff[j] {
            StepMethod::BackwardEuler
        } else {
            self.method
        }
    }
}

/// The independent sources and forward drops that a solution contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Drive {
    All,
    /// None of them: the homogeneous solution.
    None,
    /// The DC sources and the forward drops.
    Constant,
    /// 1 V or 1 A from this source only.
    Unit(usize),
}

impl Drive {
    fn has_drops(self) -> bool {
        matches!(self, Drive::All | Drive::Constant)
    }
}

/// Maximum number of per-switch-state scratch LU slots kept for non-cacheable event refinement
/// steps (refactored in place via [`Lu::refactor`] without polluting [`FactorCache`]). Together they
/// hold at most [`LU_CACHE_MAX_NNZ`] entries, as a cache does (at least one slot).
const SCRATCH_LU_ENTRIES: usize = 8;

/// One slot in the non-evicting scratch LU pool of [`StepSystem`].
struct ScratchSlot {
    method: StepMethod,
    on: SwitchKey,
    segments: Vec<usize>,
    bits: u64,
    lu: Lu,
}

/// Drops the oldest slots of the scratch pool until factors with `nnz` stored entries fit.
fn make_scratch_room(scratch: &mut Vec<ScratchSlot>, nnz: usize) {
    let mut stored: usize = scratch.iter().map(|s| s.lu.nnz()).sum();
    while scratch.len() >= SCRATCH_LU_ENTRIES
        || (!scratch.is_empty() && stored + nnz > LU_CACHE_MAX_NNZ)
    {
        stored -= scratch.remove(0).lu.nnz();
    }
}

/// Assembly and factors of the step systems ([`Engine::step`]) with buffers.
struct StepSystem {
    sys: MnaSystem,
    lu: StepFactors,
    /// Scratch LU slots keyed by `(method, on, segments)` for one-off event refinement steps.
    scratch: Vec<ScratchSlot>,
    /// Inputs of a [`LinearMap`].
    inputs: Vec<f64>,
    /// Scratch output buffer for compact row-subset [`LinearMap`] evaluation.
    map_buf: Vec<f64>,
    /// Buffer of the substitution, and its result.
    work: Vec<f64>,
    x: Vec<f64>,
    /// h·X′_j per stage and state, and the history of a stage ([`Engine::sdirk_step`]).
    stages: Vec<f64>,
    stage_hist: Vec<History>,
}

impl StepSystem {
    fn new(eng: &Engine) -> Self {
        Self {
            sys: MnaSystem::new(eng.n_nodes, eng.nb),
            lu: StepFactors::default(),
            scratch: Vec::new(),
            inputs: Vec::new(),
            map_buf: Vec::new(),
            work: Vec::new(),
            x: Vec::new(),
            stages: Vec::new(),
            stage_hist: Vec::new(),
        }
    }
}

/// Factors and maps that the runs of one circuit with the same [`SwitchingOptions::h_max`] share: the
/// periods of a steady state meet the same systems again.
#[derive(Default)]
pub(super) struct RunCache {
    step: Option<StepSystem>,
    consistent: ConsistentCache,
    laws: OnceCell<Laws>,
    stiff: Vec<(Vec<bool>, Rc<Relaxation>)>,
}

/// Result of [`Circuit::state_equations`].
pub(super) struct StateEquations {
    /// A, row-major.
    pub a: Vec<f64>,
    /// b.
    pub b: Vec<f64>,
    /// The capacitor loops and inductor cut sets, one row L over x each: L·x is the sum of the sources
    /// in the law, so that L·A = 0 for constant sources.
    pub laws: Vec<Vec<f64>>,
}

/// Result of [`Circuit::piece_equations`]: the parts of a consistent solution that are proportional to
/// the states x and to a source u and its derivative, dx/dt = A·x + (b_u + b_du·d/dt)·u and z = C·x +
/// (d_u + d_du·d/dt)·u with z the node voltages (V, node 1 first) followed by the element currents (A).
pub(super) struct PieceEquations {
    /// A, row-major.
    pub a: Vec<f64>,
    /// C by columns: the values z per unit of each state.
    pub c: Vec<Vec<f64>>,
    /// (b_u, b_du) per state, empty without a source.
    pub b: Vec<(f64, f64)>,
    /// (d_u, d_du) per value of z, empty without a source.
    pub d: Vec<(f64, f64)>,
}

/// Precomputed layouts of one circuit.
struct Engine<'c> {
    c: &'c Circuit,
    n_nodes: usize,
    /// Branch per element in the step system (sources, inductors, switches, diodes).
    map: Vec<Option<usize>>,
    nb: usize,
    /// Branch per element in the consistent system (also capacitors).
    map_c: Vec<Option<usize>>,
    nb_c: usize,
    /// State index per element (capacitors and inductors).
    state_of: Vec<Option<usize>>,
    abs_tol: f64,
    /// `consistent` solves the DC operating point (capacitors open, inductors short)
    /// instead of holding the states.
    dc: bool,
    /// Transformers and isolated-winding references.
    mag: Magnetics,
    /// Largest time constant (s) of an off-state loop that counts as stiff (0: none; module
    /// docs).
    tau_stiff: f64,
    /// LU factorisations so far (count).
    factorizations: Cell<usize>,
    /// Linear solves so far (count).
    solves: Cell<usize>,
    /// Largest LU fill of a step system so far (count).
    nnz_lu: Cell<usize>,
    /// Systems and factors of [`Self::consistent`].
    consistent_cache: RefCell<ConsistentCache>,
    /// Diodes and IGBTs (elements with a forward drop), in element order.
    diodes: Vec<usize>,
    /// Capacitor loops and inductor cut sets, found when a consistent system first turns out
    /// singular (module docs, "Capacitor loops", "Inductor cut sets").
    laws: OnceCell<Laws>,
    /// Largest violation of one of these laws by the states of the last consistent solve,
    /// relative to the magnitude of its terms (dimensionless; 0 without laws).
    loop_residual: Cell<f64>,
    /// Offset (s) added to the time at which the independent sources are evaluated: 0, or
    /// ∓[`Engine::jump_side`] for the left and right limit at a source jump (module docs,
    /// "Capacitor loops").
    source_shift: Cell<f64>,
    /// Closed loop: the duty cycles of the controlled gates (module `control`); `None` without
    /// a controller.
    control: RefCell<Option<LoopState>>,
    /// Junction temperatures (°C) that the control loop reads.
    t_j: Option<&'c RefCell<Vec<f64>>>,
    /// Thyristors, in element order, and per element whether one conducted up to the instant that is
    /// being settled: it stays on without a gate signal then.
    thyristors: Vec<usize>,
    latched: Vec<Cell<bool>>,
    /// Non-linear inductors and capacitors, in element order.
    curves: Vec<Curve<'c>>,
    /// Segments of `curves` to take instead of those at the state (one per entry of `curves`; for
    /// the state equations of a segment).
    fixed_segments: Option<Vec<usize>>,
    /// On-state parameters (r_on in Ω, v_f0 or v_ce0 in V) that replace those of the elements: set
    /// during a run with junction temperatures ([`OnStateUpdate`]), else `None` for every element.
    on_state: RefCell<Vec<Option<(f64, f64)>>>,
    /// Forward drop (V) per element ([`Self::forward_drop`]).
    drops: Vec<Cell<Option<f64>>>,
    states: Vec<StateElement>,
    /// Independent sources that are not constant.
    varying: Vec<usize>,
    /// Results of [`Self::relaxation`].
    stiff_cache: RefCell<Vec<(Vec<bool>, Rc<Relaxation>)>>,
    /// Longest period (s) of the fixed gate signals, and their next edge (s) as last calculated.
    longest_gate: f64,
    next_edge: Cell<f64>,
    /// Per element with a fixed gate signal: its state from the first to the second instant (s).
    gate_states: Vec<Cell<(f64, f64, bool)>>,
    /// Precomputed linear capacitors for [`Self::stamp_step_rhs`]: `(element, state, a, b, c)`.
    rhs_caps: Vec<(usize, usize, NodeId, NodeId, f64)>,
    /// Precomputed linear inductors for [`Self::stamp_step_rhs`]: `(element, state, branch, l)`.
    rhs_inds: Vec<(usize, usize, usize, f64)>,
    /// Precomputed independent sources for [`Self::stamp_step_rhs`]: `(element, branch, a, b)`.
    rhs_sources: Vec<(usize, Option<usize>, NodeId, NodeId)>,
    /// Precomputed forward-drop elements for [`Self::stamp_step_rhs`]: `(element, branch)`.
    rhs_drops: Vec<(usize, usize)>,
    /// Precomputed element-current readers for [`Self::read_step`] (only needed currents).
    read_elems: Vec<ReadElem>,
    /// Active row indices of `Sol::values` needed by a step [`LinearMap`]; `None` means all rows.
    active_rows: Option<Vec<usize>>,
    /// False for one-shot linearisations ([`Circuit::piece_equations`]) that would discard a map.
    build_maps: bool,
}

/// Compact element-current descriptor for [`Engine::read_step`].
#[derive(Clone, Copy)]
enum ReadElem {
    Branch {
        element: usize,
        branch: usize,
    },
    Resistor {
        element: usize,
        a: NodeId,
        b: NodeId,
        inv_r: f64,
    },
    CurrentSource {
        element: usize,
    },
    Vccs {
        element: usize,
        gm: f64,
        c0: NodeId,
        c1: NodeId,
    },
    Capacitor {
        element: usize,
        state: usize,
        a: NodeId,
        b: NodeId,
        c: f64,
    },
    NonlinearCapacitor {
        element: usize,
        curve_idx: usize,
        a: NodeId,
        b: NodeId,
    },
}

/// The element of a state.
struct StateElement {
    /// Index of the element, and its terminals.
    element: usize,
    a: NodeId,
    b: NodeId,
    /// Step-system branch index for inductors and transformer windings (`None` for capacitors).
    branch: Option<usize>,
    /// Capacitor (x = v_a − v_b, y = i); else inductor or winding (x = i, y = v_a − v_b − r·i).
    capacitor: bool,
    /// Winding resistance in Ω (0 for an inductor).
    r: f64,
}

impl StateElement {
    fn new(c: &Circuit, element: usize, branch: Option<usize>) -> Self {
        let e = &c.elements[element];
        Self {
            element,
            a: e.a,
            b: e.b,
            branch,
            capacitor: e.kind.is_capacitor(),
            r: e.winding_r_i0().map_or(0.0, |(r, _)| r),
        }
    }

    /// x and y = k·dx/dt in the solution `sol`.
    #[inline]
    fn x_y(&self, sol: &Sol) -> (f64, f64) {
        let v = sol.volt(self.a) - sol.volt(self.b);
        let i = sol.i()[self.element];
        if self.capacitor {
            (v, i)
        } else {
            (i, v - self.r * i)
        }
    }

    /// State value x directly from step-system unknowns `xs` (skipping full current readout).
    #[inline]
    fn x_from_unknowns(&self, xs: &[f64], n_nodes: usize) -> f64 {
        if self.capacitor {
            let va = self.a.0.checked_sub(1).map_or(0.0, |k| xs[k]);
            let vb = self.b.0.checked_sub(1).map_or(0.0, |k| xs[k]);
            va - vb
        } else {
            xs[n_nodes + self.branch.expect("inductive state has branch")]
        }
    }
}

/// What a run needs besides its options, start state and observer ([`Circuit::run_switching`]).
#[derive(Default)]
pub(super) struct RunSetup<'a, 'c> {
    pub control: Option<(&'c ControlLoop, &'c mut (dyn Controller + 'c))>,
    /// Changes of the on-state parameters during the run.
    pub on_state: Option<OnStateUpdate<'a>>,
    /// Factors of earlier runs of the same circuit with the same `h_max`, without `on_state`.
    pub cache: Option<&'a mut RunCache>,
    /// The waveforms to keep; `None` for all.
    pub recording: Option<&'a Recording>,
    /// The end of the run that this one continues: the state changes at its start are events then.
    pub after: Option<&'a RunEnd>,
    /// Switch states before the start, for the thyristors that conduct without a gate signal; those of
    /// `after` if `None`.
    pub before: Option<&'a [bool]>,
    /// Names of the devices whose junction temperatures the control loop can read, and these
    /// temperatures (°C), which [`OnStateUpdate::update`] keeps up to date.
    pub t_j: Option<(&'a [String], &'c RefCell<Vec<f64>>)>,
    /// True when the caller discards [`Run::end`] (standalone public transient entry points),
    /// allowing `Engine::restrict_outputs` to skip unrecorded non-state currents.
    pub restrict_outputs: bool,
}

/// Solution and switch states at the end of a run, before the events of that instant.
pub(super) struct RunEnd {
    sol: Sol,
    pub on: Vec<bool>,
}

/// Result of [`Circuit::run_switching`].
pub(super) struct Run {
    pub waveforms: SwitchingResult,
    /// Empty without a controller.
    pub trace: ControlTrace,
    pub end: RunEnd,
}

/// On-state parameters that change during a run ([`super::thermal_run`]).
pub(super) struct OnStateUpdate<'a> {
    /// The parameters may change at the multiples of this time (s, > 0).
    pub interval: f64,
    /// Called with the recorded waveforms up to such a time, the point right before the events of that
    /// instant included; returns the new parameters (element, r_on in Ω, v_f0 or v_ce0 in V).
    #[allow(clippy::type_complexity)]
    pub update: &'a mut dyn FnMut(&SwitchingResult) -> Result<Vec<(usize, f64, f64)>>,
}

/// A non-linear reactive element of a circuit.
struct Curve<'c> {
    /// Index of the element.
    element: usize,
    /// Index of its state.
    state: usize,
    curve: &'c ReactiveCurve,
}

/// A loop law Σ y_k·v_k + Σ y_j·V_j(t) = 0 between the voltages v_k of capacitors and the
/// values V_j of independent voltage sources: a left null vector y of the voltage-law rows of
/// the consistent system (the loop may also run through VCVS and the virtual short of an ideal
/// amplifier, whose rows have no right-hand side). The held capacitor voltages make these rows
/// linearly dependent, so the row of the capacitor `pivot` is replaced by the time derivative
/// of the law, Σ y_k·i_k/C_k = −Σ y_j·dV_j/dt.
struct CapLoop {
    /// Capacitor element whose voltage row is replaced.
    pivot: usize,
    /// (capacitor element, y_k), the pivot included.
    caps: Vec<(usize, f64)>,
    /// (voltage source element, y_j).
    sources: Vec<(usize, f64)>,
}

/// The inductive elements of a switch state whose currents off-state elements bind (module docs, "Stiff
/// off-state loops").
struct Relaxation {
    /// Per element: an inductor or winding that is a stiff loop of its own.
    elements: Vec<bool>,
    /// True if any entry of `elements` is true.
    has_elements: bool,
    /// Current laws of the parts that several inductive elements and off-state elements connect to the
    /// rest.
    cuts: Vec<CutLaw>,
    /// The inductive elements in `cuts`, with all windings of their transformers.
    in_cuts: Vec<usize>,
}

impl Relaxation {
    fn is_empty(&self) -> bool {
        self.cuts.is_empty() && !self.has_elements
    }
}

/// The laws that tie the states of a circuit to each other and to its sources.
struct Laws {
    loops: Vec<CapLoop>,
    cuts: Vec<CutLaw>,
    /// The states in them: the capacitors of the loops, the inductors of the cut sets, and all windings
    /// of a transformer that has one in a cut set.
    elements: Vec<usize>,
}

fn layout(c: &Circuit, with_caps: bool) -> (Vec<Option<usize>>, usize) {
    let mut n = 0;
    let map = c
        .elements
        .iter()
        .map(|e| {
            let has =
                e.has_branch_current() || e.is_switched() || (with_caps && e.kind.is_capacitor());
            has.then(|| {
                n += 1;
                n - 1
            })
        })
        .collect();
    (map, n)
}

impl<'c> Engine<'c> {
    /// Layouts of `c` with switching hysteresis `abs_tol` (V or A); `dc` selects the DC
    /// operating-point solve. Also returns the state elements (capacitors and inductors in
    /// element order).
    fn new(c: &'c Circuit, abs_tol: f64, dc: bool) -> (Self, Vec<usize>) {
        let varies = |e: &super::Element| match &e.kind {
            ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
                !matches!(w, super::Waveform::Dc { .. })
            }
            _ => false,
        };
        let drop = |e: &super::Element| match e.kind {
            ElementKind::Diode { v_f0, .. } => Some(v_f0),
            ElementKind::Igbt { v_ce0, .. } => Some(v_ce0),
            ElementKind::Thyristor { v_t0, .. } => Some(v_t0),
            _ => None,
        };
        let (map, nb) = layout(c, false);
        let (map_c, nb_c) = layout(c, true);
        let mut state_elements = Vec::new();
        let state_of: Vec<Option<usize>> = c
            .elements
            .iter()
            .enumerate()
            .map(|(j, e)| {
                e.is_state().then(|| {
                    state_elements.push(j);
                    state_elements.len() - 1
                })
            })
            .collect();
        let curves: Vec<_> = state_elements
            .iter()
            .enumerate()
            .filter_map(|(state, &element)| {
                let curve = c.elements[element].kind.curve()?;
                Some(Curve {
                    element,
                    state,
                    curve,
                })
            })
            .collect();
        let mut rhs_caps = Vec::new();
        let mut rhs_inds = Vec::new();
        let mut rhs_sources = Vec::new();
        let mut rhs_drops = Vec::new();
        for (j, e) in c.elements.iter().enumerate() {
            match (&e.kind, map[j]) {
                (ElementKind::Capacitor { c: cap, .. }, None) => {
                    rhs_caps.push((j, state_of[j].expect("state"), e.a, e.b, *cap));
                }
                (ElementKind::Inductor { l, .. }, Some(br)) => {
                    rhs_inds.push((j, state_of[j].expect("state"), br, *l));
                }
                (ElementKind::VoltageSource(_) | ElementKind::CurrentSource(_), br) => {
                    rhs_sources.push((j, br, e.a, e.b));
                }
                (
                    ElementKind::Diode { .. }
                    | ElementKind::Igbt { .. }
                    | ElementKind::Thyristor { .. },
                    Some(br),
                ) => {
                    rhs_drops.push((j, br));
                }
                _ => {}
            }
        }
        let read_elems = build_read_elems(c, &map, &state_of, &curves, None);
        let states: Vec<StateElement> = state_elements
            .iter()
            .map(|&j| StateElement::new(c, j, map[j]))
            .collect();
        let eng = Engine {
            c,
            n_nodes: c.node_count(),
            map,
            nb,
            map_c,
            nb_c,
            state_of,
            abs_tol,
            dc,
            mag: Magnetics::new(c, &[]),
            tau_stiff: 0.0,
            factorizations: Cell::new(0),
            solves: Cell::new(0),
            nnz_lu: Cell::new(0),
            consistent_cache: RefCell::default(),
            diodes: c
                .elements
                .iter()
                .enumerate()
                .filter(|(_, e)| {
                    matches!(
                        e.kind,
                        ElementKind::Diode { .. }
                            | ElementKind::Igbt { .. }
                            | ElementKind::Thyristor { .. }
                    )
                })
                .map(|(j, _)| j)
                .collect(),
            laws: OnceCell::new(),
            loop_residual: Cell::new(0.0),
            source_shift: Cell::new(0.0),
            control: RefCell::new(None),
            t_j: None,
            thyristors: (0..c.elements.len())
                .filter(|&j| matches!(c.elements[j].kind, ElementKind::Thyristor { .. }))
                .collect(),
            latched: vec![Cell::new(false); c.elements.len()],
            curves,
            fixed_segments: None,
            on_state: RefCell::new(vec![None; c.elements.len()]),
            drops: c.elements.iter().map(|e| Cell::new(drop(e))).collect(),
            states,
            varying: (0..c.elements.len())
                .filter(|&j| varies(&c.elements[j]))
                .collect(),
            stiff_cache: RefCell::default(),
            longest_gate: c
                .elements
                .iter()
                .filter_map(|e| e.gate().map(Pwm::period))
                .fold(0.0, f64::max),
            next_edge: Cell::new(f64::NEG_INFINITY),
            gate_states: vec![Cell::new((0.0, 0.0, false)); c.elements.len()],
            rhs_caps,
            rhs_inds,
            rhs_sources,
            rhs_drops,
            read_elems,
            active_rows: None,
            build_maps: true,
        };
        (eng, state_elements)
    }

    /// Narrows [`Self::read_elems`] and step [`LinearMap`] rows to the nodes and elements actually
    /// read during a standalone run (no shared [`RunCache`] and no controller).
    fn restrict_outputs(&mut self, recording: &Recording, record_any: bool) {
        let ne = self.c.elements.len();
        let mut need_node = vec![false; self.n_nodes];
        let mut need_elem = vec![false; ne];
        if record_any {
            for &k in &recording.nodes {
                need_node[k] = true;
            }
            for &j in &recording.elements {
                need_elem[j] = true;
            }
        }
        let mut mark_node = |n: NodeId| {
            if let Some(k) = n.0.checked_sub(1) {
                need_node[k] = true;
            }
        };
        for s in &self.states {
            need_elem[s.element] = true;
            mark_node(s.a);
            mark_node(s.b);
        }
        for &j in &self.diodes {
            need_elem[j] = true;
            mark_node(self.c.elements[j].a);
            mark_node(self.c.elements[j].b);
        }
        for (j, e) in self.c.elements.iter().enumerate() {
            if e.is_switched() {
                need_elem[j] = true;
                mark_node(e.a);
                mark_node(e.b);
            }
        }
        self.read_elems = build_read_elems(
            self.c,
            &self.map,
            &self.state_of,
            &self.curves,
            Some(&need_elem),
        );
        let total = self.n_nodes + ne;
        let mut rows = Vec::with_capacity(total);
        for (k, &needed) in need_node.iter().enumerate() {
            if needed {
                rows.push(k);
            }
        }
        for (j, &needed) in need_elem.iter().enumerate() {
            if needed {
                rows.push(self.n_nodes + j);
            }
        }
        // Only pay the scatter pass in `LinearMap::apply_into` when at least 25% of rows are
        // skipped; otherwise writing directly into `Sol::values` is faster.
        self.active_rows = (rows.len() * 4 < total * 3).then_some(rows);
    }
}

/// Builds the compact [`ReadElem`] list for [`Engine::read_step`], optionally filtered to `needed`.
fn build_read_elems(
    c: &Circuit,
    map: &[Option<usize>],
    state_of: &[Option<usize>],
    curves: &[Curve<'_>],
    needed: Option<&[bool]>,
) -> Vec<ReadElem> {
    let mut out = Vec::new();
    for (j, e) in c.elements.iter().enumerate() {
        if needed.is_some_and(|mask| !mask[j]) {
            continue;
        }
        match (&e.kind, map[j]) {
            (_, Some(branch)) => out.push(ReadElem::Branch { element: j, branch }),
            (ElementKind::Resistor { r }, None) => out.push(ReadElem::Resistor {
                element: j,
                a: e.a,
                b: e.b,
                inv_r: 1.0 / r,
            }),
            (ElementKind::CurrentSource(_), None) => {
                out.push(ReadElem::CurrentSource { element: j })
            }
            (ElementKind::Vccs { gm, control }, None) => out.push(ReadElem::Vccs {
                element: j,
                gm: *gm,
                c0: control[0],
                c1: control[1],
            }),
            (ElementKind::Capacitor { c: cap, .. }, None) => out.push(ReadElem::Capacitor {
                element: j,
                state: state_of[j].expect("state"),
                a: e.a,
                b: e.b,
                c: *cap,
            }),
            (ElementKind::NonlinearCapacitor { .. }, None) => {
                let curve_idx = curves
                    .iter()
                    .position(|cv| cv.element == j)
                    .expect("non-linear element");
                out.push(ReadElem::NonlinearCapacitor {
                    element: j,
                    curve_idx,
                    a: e.a,
                    b: e.b,
                });
            }
            _ => {}
        }
    }
    out
}

impl Engine<'_> {
    /// [`Lu::factor`], counted.
    fn factor(&self, a: &mut SparseMatrix) -> Result<Lu> {
        self.factorizations.set(self.factorizations.get() + 1);
        Lu::factor(a)
    }

    /// Numerically refactorises `lu` in place for `a`, falling back to [`Lu::factor`] when the
    /// pattern changed or a pivot became too small; counted as a factorisation.
    fn refactor_lu(&self, lu: &mut Lu, a: &mut SparseMatrix) -> Result<()> {
        self.factorizations.set(self.factorizations.get() + 1);
        if !lu.refactor(a)? {
            *lu = Lu::factor(a)?;
        }
        Ok(())
    }

    fn count_solve(&self) {
        self.solves.set(self.solves.get() + 1);
    }

    /// Takes over the factors of earlier runs of the same circuit; `h_max` (s) must be theirs.
    fn use_cache(&mut self, cache: &mut RunCache) {
        self.consistent_cache = RefCell::new(std::mem::take(&mut cache.consistent));
        self.stiff_cache = RefCell::new(std::mem::take(&mut cache.stiff));
        self.laws = std::mem::take(&mut cache.laws);
    }

    /// Counterpart of [`Self::use_cache`] at the end of a run.
    fn fill_cache(&mut self, cache: &mut RunCache) {
        cache.consistent = self.consistent_cache.take();
        cache.stiff = self.stiff_cache.take();
        cache.laws = std::mem::take(&mut self.laws);
    }

    /// Value (V or A) of the independent source `j` at `t` (s) in `drive`; 0 for other elements.
    fn drive(&self, j: usize, t: f64, drive: Drive) -> f64 {
        let (ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w)) =
            &self.c.elements[j].kind
        else {
            return 0.0;
        };
        match (drive, w) {
            (Drive::All, w) => w.value(t),
            (Drive::Constant, super::Waveform::Dc { value }) => *value,
            (Drive::Unit(k), _) if k == j => 1.0,
            _ => 0.0,
        }
    }

    /// Inputs of a [`LinearMap`] (count) with `states` values of the states: these, one for the constant
    /// sources and drops, and one per varying source.
    fn map_inputs(&self, states: usize) -> usize {
        states + 1 + self.varying.len()
    }

    /// The drive of the input `k` of a map after `states` values of the states.
    fn drive_of_input(&self, k: usize, states: usize) -> Drive {
        match k.checked_sub(states) {
            None => Drive::None,
            Some(0) => Drive::Constant,
            Some(q) => Drive::Unit(self.varying[q - 1]),
        }
    }

    /// Appends the inputs of a map after the states: those of the sources at `t` (s).
    fn push_drive(&self, inputs: &mut Vec<f64>, t: f64, drive: Drive) {
        inputs.push(f64::from(u8::from(drive.has_drops())));
        inputs.extend(self.varying.iter().map(|&j| self.drive(j, t, drive)));
    }

    /// True if a system with `states` state inputs that was solved `uses` times gets its map (module
    /// `step_map`).
    fn wants_map(&self, states: usize, uses: usize) -> bool {
        let (inputs, outputs) = (
            self.map_inputs(states),
            self.n_nodes + self.c.elements.len(),
        );
        // An empty circuit has no outputs.
        outputs > 0 && uses >= inputs && inputs * outputs <= MAX_MAP_VALUES
    }

    /// [`Self::wants_map`] for a step system whose outputs may be restricted to [`Self::active_rows`].
    fn wants_step_map(&self, states: usize, uses: usize) -> bool {
        let outputs = self
            .active_rows
            .as_ref()
            .map_or(self.n_nodes + self.c.elements.len(), Vec::len);
        let inputs = self.map_inputs(states);
        outputs > 0 && uses >= inputs && inputs * outputs <= MAX_MAP_VALUES
    }

    /// Inductance (H) or capacitance (F) of the inductor or capacitor `j` at its state `x` (A or V):
    /// the incremental value of a non-linear element.
    fn reactance(&self, j: usize, x: f64) -> f64 {
        if let Some(segments) = &self.fixed_segments {
            for (c, &s) in self.curves.iter().zip(segments) {
                if c.element == j {
                    return c.curve.slope(s);
                }
            }
        }
        self.c.elements[j].kind.incremental(x).unwrap_or(0.0)
    }

    /// Characteristic of state `k`, if it is not linear.
    fn curve_of_state(&self, k: usize) -> Option<&ReactiveCurve> {
        self.curves.iter().find(|c| c.state == k).map(|c| c.curve)
    }

    fn ev(&self, sol: &Sol, j: usize) -> f64 {
        let e = &self.c.elements[j];
        sol.volt(e.a) - sol.volt(e.b)
    }

    /// Consistent solution at `t` for states `x` and switch states `on`.
    ///
    /// With `relax`, the inductors and windings marked in it (stiff off-state loops of
    /// `on`) are relaxed to their quasi-static state instead of holding their current (module
    /// docs): their current is free and their own di/dt is 0, so a stiff inductor is a short
    /// and a stiff winding k carries the voltage R_k·i_k + Σ_l L_kl·di_l/dt of the
    /// non-stiff windings l of its transformer, whose di_l/dt are extra unknowns with the
    /// rows v_l − R_l·i_l = Σ_m L_lm·di_m/dt (m non-stiff). Of each stiff cut set the current of one
    /// element follows from the current law, and the derivative of the law replaces its row.
    fn consistent(
        &self,
        t: f64,
        x: &[f64],
        on: &[bool],
        relax: Option<&Relaxation>,
    ) -> Result<Sol> {
        // Time at which the sources are evaluated (the side of a source jump at `t`).
        let ts = t + self.source_shift.get();
        let laws = self.laws.get().filter(|_| !self.dc);
        self.loop_residual
            .set(laws.map_or(0.0, |l| self.law_residual(l, ts, x)));
        // The laws contain the incremental values of non-linear elements.
        let has_laws = laws.is_some() || relax.is_some_and(|r| !r.cuts.is_empty());
        let segments: Vec<usize> = match (has_laws, &self.fixed_segments) {
            (false, _) => Vec::new(),
            (_, Some(s)) => s.clone(),
            _ => self
                .curves
                .iter()
                .map(|c| c.curve.segment_at(x[c.state]))
                .collect(),
        };
        // The solution is linear in the states and sources; a law also has the derivatives of the
        // varying sources.
        let linear =
            !self.dc && self.curves.is_empty() && (laws.is_none() || self.varying.is_empty());
        let mut cache = self.consistent_cache.borrow_mut();
        let ConsistentCache {
            systems,
            lu,
            inputs,
            work,
            y,
        } = &mut *cache;
        let relaxed = relax.is_some();
        let known = lu.lookup(|(o, r, s)| o.as_slice() == on && *r == relaxed && *s == segments);
        let mut sol = Sol::new(self.n_nodes, self.c.elements.len());
        if let Some(map) = lu.current().filter(|_| known).and_then(|e| e.map.as_ref()) {
            inputs.clear();
            inputs.extend_from_slice(x);
            self.push_drive(inputs, ts, Drive::All);
            self.apply_map(map, inputs, &mut sol)?;
            return Ok(sol);
        }

        let mut n_extra = 0;
        if let Some(r) = relax {
            for g in &self.mag.groups {
                if g.elements.iter().any(|&e| r.elements[e]) {
                    n_extra += g.elements.iter().filter(|&&e| !r.elements[e]).count();
                }
            }
        }
        let k = match systems.iter().position(|(n, _)| *n == n_extra) {
            Some(k) => k,
            None => {
                let sys = MnaSystem::new(self.n_nodes, self.nb_c + n_extra);
                systems.push((n_extra, sys));
                systems.len() - 1
            }
        };
        let sys = &mut systems[k].1;
        self.stamp_consistent(sys, ts, x, on, relax, Drive::All);
        if !known {
            let factors = match self.factor(&mut sys.a) {
                // Laws that are not known yet: find them and solve again.
                Err(Error::SingularMatrix) if !self.dc && self.laws.get().is_none() => {
                    let laws = self.find_laws();
                    if laws.elements.is_empty() {
                        return Err(Error::SingularMatrix);
                    }
                    let _ = self.laws.set(laws);
                    // Factors without the rows of the laws.
                    *lu = FactorCache::default();
                    drop(cache);
                    return self.consistent(t, x, on, relax);
                }
                other => other?,
            };
            lu.insert((on.to_vec(), relaxed, segments), factors);
        }
        let entry = lu.current().expect("factorised");
        entry.lu.solve_into(&sys.b, work, y)?;
        self.count_solve();
        entry.uses += 1;
        self.read_consistent(y, ts, Drive::All, &mut sol);
        if self.build_maps && linear && self.wants_map(x.len(), entry.uses) {
            let mut unit = vec![0.0; x.len()];
            let mut column = Sol::new(self.n_nodes, self.c.elements.len());
            let map = LinearMap::build(sol.values.len(), self.map_inputs(x.len()), |k, out| {
                let drive = self.drive_of_input(k, x.len());
                if let Some(v) = unit.get_mut(k) {
                    *v = 1.0;
                }
                self.stamp_consistent(sys, ts, &unit, on, relax, drive);
                if let Some(v) = unit.get_mut(k) {
                    *v = 0.0;
                }
                entry.lu.solve_into(&sys.b, work, y)?;
                self.count_solve();
                self.read_consistent(y, ts, drive, &mut column);
                out.copy_from_slice(&column.values);
                Ok(())
            })?;
            lu.set_map(map);
        }
        Ok(sol)
    }

    /// Solution `sol` of a system from its map; counts as a linear solve.
    fn apply_map(&self, map: &LinearMap, inputs: &[f64], sol: &mut Sol) -> Result<()> {
        map.apply(inputs, &mut sol.values);
        #[cfg(test)]
        super::lu::roundoff::apply(&mut sol.values);
        self.count_solve();
        if sol.values.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Error::NonFinite("MNA solution".into()))
        }
    }

    /// [`Self::apply_map`] supporting compact row subsets via `buf`.
    fn apply_map_into(
        &self,
        map: &LinearMap,
        inputs: &[f64],
        buf: &mut Vec<f64>,
        sol: &mut Sol,
    ) -> Result<()> {
        let finite = map.apply_into(inputs, buf, &mut sol.values);
        #[cfg(test)]
        super::lu::roundoff::apply(&mut sol.values);
        self.count_solve();
        if finite {
            Ok(())
        } else {
            Err(Error::NonFinite("MNA solution".into()))
        }
    }

    /// The solution of the consistent system from its unknowns `y`.
    fn read_consistent(&self, y: &[f64], ts: f64, drive: Drive, sol: &mut Sol) {
        sol.values[..self.n_nodes].copy_from_slice(&y[..self.n_nodes]);
        for (j, e) in self.c.elements.iter().enumerate() {
            sol.values[self.n_nodes + j] = match (&e.kind, self.map_c[j]) {
                (ElementKind::Resistor { r }, _) => self.ev(sol, j) / r,
                (ElementKind::CurrentSource(_), _) => self.drive(j, ts, drive),
                (ElementKind::Vccs { gm, control }, _) => {
                    gm * (sol.volt(control[0]) - sol.volt(control[1]))
                }
                (_, Some(br)) => y[self.n_nodes + br],
                _ => 0.0,
            };
        }
    }

    /// Largest violation of the `laws` by the states `x` with the sources at `ts` (s), relative to the
    /// magnitude of the terms (dimensionless).
    fn law_residual(&self, laws: &Laws, ts: f64, x: &[f64]) -> f64 {
        let state = |j: usize| self.state_of[j].map_or(0.0, |k| x[k]);
        let relative = |terms: &mut dyn Iterator<Item = f64>| {
            let (rho, scale) = terms.fold((0.0, 0.0), |(r, m): (f64, f64), v| (r + v, m + v.abs()));
            if scale > 0.0 {
                rho.abs() / scale
            } else {
                0.0
            }
        };
        let mut residual: f64 = 0.0;
        for l in &laws.loops {
            let caps = l.caps.iter().map(|&(j, y)| y * state(j));
            let sources = l.sources.iter().map(|&(j, y)| y * self.source(j, ts).0);
            residual = residual.max(relative(&mut caps.chain(sources)));
        }
        for l in &laws.cuts {
            let coils = l.terms.iter().map(|&(j, s)| s * state(j));
            let sources = l.sources.iter().map(|&(j, s)| s * self.source(j, ts).0);
            residual = residual.max(relative(&mut coils.chain(sources)));
        }
        residual
    }

    /// Assembles the system of [`Self::consistent`] with the sources and drops of `drive` at `ts` (s).
    fn stamp_consistent(
        &self,
        sys: &mut MnaSystem,
        ts: f64,
        x: &[f64],
        on: &[bool],
        relax: Option<&Relaxation>,
        drive: Drive,
    ) {
        let is_relaxed = |j: usize| relax.is_some_and(|r| r.elements[j]);
        // Extra unknown di_l/dt per non-stiff winding of a transformer with a stiff winding.
        let mut extra: Vec<Option<usize>> = vec![None; self.c.elements.len()];
        let mut n_extra = 0;
        if relax.is_some() {
            for g in &self.mag.groups {
                if g.elements.iter().any(|&e| is_relaxed(e)) {
                    for &e in g.elements.iter().filter(|&&e| !is_relaxed(e)) {
                        extra[e] = Some(self.nb_c + n_extra);
                        n_extra += 1;
                    }
                }
            }
        }
        sys.a.clear_values();
        sys.b.iter_mut().for_each(|v| *v = 0.0);
        let on_state = self.on_state.borrow();
        for (j, e) in self.c.elements.iter().enumerate() {
            if self.dc {
                e.stamp_dc_switched(sys, self.map_c[j], ts, on[j]);
            } else if let (true, Some(br)) = (is_relaxed(j), self.map_c[j]) {
                // Free current, v_a − v_b − R·i − (coupling below) = 0.
                let r = e.winding_r_i0().map_or(0.0, |(r, _)| r);
                sys.resistive_branch(br, e.a, e.b, r);
            } else if matches!(
                e.kind,
                ElementKind::VoltageSource(_) | ElementKind::CurrentSource(_)
            ) {
                sys.source(self.map_c[j], e.a, e.b, self.drive(j, ts, drive));
            } else {
                let s = self.state_of[j].map_or(0.0, |k| x[k]);
                e.stamp_consistent(sys, self.map_c[j], ts, s, on[j], on_state[j]);
                if let Some(br) = self.map_c[j].filter(|_| e.is_switched() && !drive.has_drops()) {
                    // The right-hand side of a switched element is its forward drop.
                    let k = sys.branch_row(br);
                    sys.b[k] = 0.0;
                }
            }
        }
        for g in &self.mag.groups {
            for (k, &ek) in g.elements.iter().enumerate() {
                // Row of winding k: its branch row (stiff) or its extra row (non-stiff).
                let row = match (extra[ek], self.map_c[ek]) {
                    (Some(d), _) => {
                        let e = &self.c.elements[ek];
                        sys.voltage_row(d, e.a, e.b);
                        let r = e.winding_r_i0().map_or(0.0, |(r, _)| r);
                        let i = self.state_of[ek].map_or(0.0, |s| x[s]);
                        sys.branch_rhs(d, r * i);
                        d
                    }
                    (None, Some(br)) if is_relaxed(ek) => br,
                    _ => continue,
                };
                for (l, &el) in g.elements.iter().enumerate() {
                    if let Some(d) = extra[el] {
                        sys.add_branch_entry(row, d, -g.l(k, l));
                    }
                }
            }
        }
        self.mag.stamp_refs(sys);
        if self.dc {
            return;
        }
        let laws = self.laws.get();
        // Capacitor loops: the derivative of the loop law replaces the row of one capacitor.
        for l in laws.iter().flat_map(|l| &l.loops) {
            let sources = l.sources.iter();
            let dv: f64 = sources.map(|&(j, y)| y * self.source(j, ts).1).sum();
            let e = &self.c.elements[l.pivot];
            let br = self.map_c[l.pivot].expect("capacitor branch");
            let currents = l.caps.iter().map(|&(j, y)| {
                let c = self.reactance(j, self.state_of[j].map_or(0.0, |k| x[k]));
                (self.map_c[j].expect("capacitor branch"), y / c)
            });
            sys.replace_voltage_row(br, e.a, e.b, currents, -dv);
        }
        // Inductor cut sets: the derivative of the cut law replaces the held current of one element.
        let lasting = laws.map_or(&[][..], |l| &l.cuts);
        let stiff = relax.map_or(&[][..], |r| &r.cuts);
        if lasting.is_empty() && stiff.is_empty() {
            return;
        }
        let cuts: Vec<&CutLaw> = lasting.iter().chain(stiff).collect();
        for (q, pivot) in dependent_currents(&cuts, |j| !is_relaxed(j)) {
            let l = cuts[q];
            let (mut volts, mut amps) = (Vec::new(), Vec::new());
            for &(j, s) in l.terms.iter().filter(|t| !is_relaxed(t.0)) {
                if let Some(d) = extra[j] {
                    amps.push((d, s));
                } else {
                    self.add_didt(j, s, x, &mut volts, &mut amps);
                }
            }
            let mut rhs = 0.0;
            for &(j, s) in &l.sources {
                rhs -= s * self.source(j, ts).1;
            }
            // In the size of the other rows: volts instead of A/s.
            let largest = volts.iter().map(|v| v.2.abs()).fold(0.0, f64::max);
            let k = if largest > 0.0 { 1.0 / largest } else { 1.0 };
            volts.iter_mut().for_each(|v| v.2 *= k);
            amps.iter_mut().for_each(|a| a.1 *= k);
            let br = self.map_c[pivot].expect("inductive branch");
            sys.replace_current_row(br, &volts, &amps, k * rhs);
        }
    }

    /// Value and time derivative of the independent source `j` at `t` (s); 0 for other elements.
    fn source(&self, j: usize, t: f64) -> (f64, f64) {
        match &self.c.elements[j].kind {
            ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
                (w.value(t), w.derivative(t))
            }
            _ => (0.0, 0.0),
        }
    }

    /// Adds `s`·di/dt of the inductor or winding `j` in the states `x` as coefficients of element voltages (1/H) and
    /// branch currents (Ω/H).
    fn add_didt(
        &self,
        j: usize,
        s: f64,
        x: &[f64],
        volts: &mut Vec<(NodeId, NodeId, f64)>,
        amps: &mut Vec<(usize, f64)>,
    ) {
        let e = &self.c.elements[j];
        if e.kind.is_inductor() {
            let l = self.reactance(j, self.state_of[j].map_or(0.0, |k| x[k]));
            volts.push((e.a, e.b, s / l));
        } else if let Some((g, _)) = self.mag.winding_of[j] {
            for &m in &self.mag.groups[g].elements {
                // Entry (j, m) of the inverse inductance matrix.
                let k = self.mag.didt(j, |e| f64::from(u8::from(e == m)));
                let k = s * k.unwrap_or(0.0);
                let w = &self.c.elements[m];
                volts.push((w.a, w.b, k));
                if let (Some(br), Some((r, _))) = (self.map_c[m], w.winding_r_i0()) {
                    amps.push((br, -k * r));
                }
            }
        }
    }

    /// The capacitor loops and inductor cut sets of the circuit.
    fn find_laws(&self) -> Laws {
        let loops = self.find_cap_loops();
        let cuts = find_cut_laws(self.c, &self.mag.refs);
        let caps = loops.iter().flat_map(|l| &l.caps).map(|c| c.0);
        let coils =
            cuts.iter()
                .flat_map(|l| &l.terms)
                .flat_map(|&(j, _)| match self.mag.winding_of[j] {
                    Some((g, _)) => self.mag.groups[g].elements.clone(),
                    None => vec![j],
                });
        let mut elements: Vec<usize> = caps.chain(coils).collect();
        elements.sort_unstable();
        elements.dedup();
        Laws {
            loops,
            cuts,
            elements,
        }
    }

    /// The next jump after `t` (s) of a source that takes part in a capacitor loop or an inductor cut
    /// set (infinity if there is none): the states of the law jump with it.
    fn next_loop_source_jump(&self, t: f64) -> f64 {
        let Some(laws) = self.laws.get() else {
            return f64::INFINITY;
        };
        let loops = laws.loops.iter().flat_map(|l| &l.sources);
        let cuts = laws.cuts.iter().flat_map(|l| &l.sources);
        loops
            .chain(cuts)
            .filter_map(|&(j, _)| match &self.c.elements[j].kind {
                ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => {
                    Some(w.next_jump(t))
                }
                _ => None,
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// Distance (s) from a source jump at `t` (s) at which the sources are evaluated for
    /// its left and right limit: far above the rounding of the jump time, far below a step.
    fn jump_side(t: f64, h_max: f64) -> f64 {
        1e-12 * t.abs().max(h_max)
    }

    /// Capacitor voltages after the charges have redistributed at `t` (s) from the states
    /// `x`, which violate a capacitor-loop law (inconsistent start values, a source jump;
    /// module docs, "Capacitor loops"). A backward-Euler step of the short length
    /// h = [`JUMP_STEP_FRACTION`]·`h_max` moves the charges: its capacitor conductances C/h
    /// carry the loop charge, and everything else moves the result by a term linear in h
    /// (h/τ for a time constant τ at the loop, R·C or √(L·C)). Two steps from `x`, of the
    /// lengths h and h/2, are extrapolated to h = 0 (2·x(h/2) − x(h), Richardson), which
    /// leaves about (h/τ)²/2 for h ≪ τ. For h of the order of τ or above the result is off by
    /// up to the whole jump; that error decays within τ.
    /// The same step moves the flux of an inductor cut set (inductances L/h). Other currents stay.
    fn redistribute(&self, t: f64, x: &[f64], on: &[bool], h_max: f64) -> Result<Vec<f64>> {
        let hist: Vec<History> = x
            .iter()
            .map(|&v| History {
                x: v,
                x_prev: v,
                y: 0.0,
            })
            .collect();
        let stiff = self.relaxation(on);
        let rule = StepRule {
            on,
            on_mask: pack_switch_mask(on),
            stiff: &stiff.elements,
            has_stiff: stiff.has_elements,
            method: StepMethod::BackwardEuler,
            drive: Drive::All,
            cacheable: true,
            states_only: false,
        };
        let mut system = StepSystem::new(self);
        let mut after = |h: f64| -> Result<Vec<f64>> {
            let mut end = StepEnd::new(self);
            self.step(&mut system, &mut end, t, h, &hist, &rule)?;
            Ok(end.x)
        };
        let h = JUMP_STEP_FRACTION * h_max;
        let (full, half) = (after(h)?, after(0.5 * h)?);
        let mut x = x.to_vec();
        for (j, s) in self.state_of.iter().enumerate() {
            let is_cap = self.c.elements[j].kind.is_capacitor();
            let in_cut = self.laws.get().is_some_and(|l| l.elements.contains(&j));
            if let Some(k) = s.as_ref().filter(|_| is_cap || in_cut) {
                x[*k] = match self.curve_of_state(*k) {
                    // The charge or flux is what the step moves.
                    Some(c) => c.inverse(2.0 * c.value(half[*k]) - c.value(full[*k])),
                    None => 2.0 * half[*k] - full[*k],
                };
            }
        }
        Ok(x)
    }

    /// Whether the gate signals at `t` (s) ask for other switch states than `on`
    /// ([`Self::set_gates`]).
    fn gates_differ(&self, t: f64, on: &[bool]) -> bool {
        let mut g = on.to_vec();
        self.set_gates(t, &mut g);
        g != on
    }

    /// The capacitor loops of the circuit (module docs, "Capacitor loops"): the left null
    /// vectors of the voltage laws of the independent voltage sources, VCVS, ideal amplifier
    /// inputs and capacitors that contain a capacitor. Rows are reduced one by one against
    /// the pivots of the rows before them (sparse Gaussian elimination, the capacitors last);
    /// a capacitor row that reduces to zero closes a loop, and the combination of rows that
    /// produced it is the loop law. A loop of sources alone is left out (it stays singular).
    fn find_cap_loops(&self) -> Vec<CapLoop> {
        // Entries below this fraction of the largest entry of a row count as zero: the
        // coefficients are ±1 and VCVS gains, so cancellation is exact up to rounding.
        const ZERO: f64 = 1e-9;
        type Row = BTreeMap<usize, f64>;
        let add = |row: &mut Row, n: NodeId, v: f64| {
            if n != NodeId::GROUND {
                *row.entry(n.0).or_insert(0.0) += v;
            }
        };
        let is_cap = |j: usize| self.c.elements[j].kind.is_capacitor();
        let mut order: Vec<usize> = (0..self.c.elements.len())
            .filter(|&j| {
                is_cap(j)
                    || matches!(
                        self.c.elements[j].kind,
                        ElementKind::VoltageSource(_)
                            | ElementKind::Vcvs { .. }
                            | ElementKind::OpAmp { .. }
                    )
            })
            .collect();
        order.sort_by_key(|&j| is_cap(j));
        // Reduced rows in creation order: (pivot column, row over the node voltages,
        // combination of element rows that gives it).
        let mut pivots: Vec<(usize, Row, Row)> = Vec::new();
        let mut pivot_of: BTreeMap<usize, usize> = BTreeMap::new();
        let mut loops = Vec::new();
        for j in order {
            let e = &self.c.elements[j];
            let mut row = Row::new();
            match &e.kind {
                ElementKind::OpAmp { inputs } => {
                    add(&mut row, inputs[0], 1.0);
                    add(&mut row, inputs[1], -1.0);
                }
                kind => {
                    add(&mut row, e.a, 1.0);
                    add(&mut row, e.b, -1.0);
                    if let ElementKind::Vcvs { gain, control } = kind {
                        add(&mut row, control[0], -gain);
                        add(&mut row, control[1], *gain);
                    }
                }
            }
            let mut combo = Row::from([(j, 1.0)]);
            let mut scale = row.values().fold(0.0_f64, |m, v| m.max(v.abs()));
            // Eliminate with the earliest pivot that the row touches, until none is left.
            while let Some(p) = row.keys().filter_map(|c| pivot_of.get(c)).min().copied() {
                let (col, prow, pcombo) = &pivots[p];
                let f = row[col] / prow[col];
                for (c, v) in prow {
                    *row.entry(*c).or_insert(0.0) -= f * v;
                }
                for (k, v) in pcombo {
                    *combo.entry(*k).or_insert(0.0) -= f * v;
                }
                row.remove(col);
                scale = row.values().fold(scale, |m, v| m.max(v.abs()));
                row.retain(|_, v| v.abs() > ZERO * scale);
            }
            let Some((&col, _)) = row.iter().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) else {
                // Zero row: a loop law. Only a capacitor row can be replaced.
                if is_cap(j) {
                    let big = combo.values().fold(0.0_f64, |m, v| m.max(v.abs()));
                    let (mut caps, mut sources) = (Vec::new(), Vec::new());
                    for (&k, &y) in combo.iter().filter(|(_, y)| y.abs() > ZERO * big) {
                        if is_cap(k) {
                            caps.push((k, y));
                        } else if let ElementKind::VoltageSource(_) = self.c.elements[k].kind {
                            sources.push((k, y));
                        }
                    }
                    loops.push(CapLoop {
                        pivot: j,
                        caps,
                        sources,
                    });
                }
                continue;
            };
            pivot_of.insert(col, pivots.len());
            pivots.push((col, row, combo));
        }
        loops
    }

    /// The diode or IGBT whose state contradicts `sol` the most (the most negative on-state
    /// current, else the largest forward voltage of an off element whose gate allows it),
    /// beyond the hysteresis `abs_tol` (a forward voltage also beyond the round-off
    /// r_off·4ε·max|i| of its off-state current, module docs); `None` when all are consistent.
    /// `leakage` is a current (A) up to which an on-state current counts as zero besides.
    fn violating(
        &self,
        t: f64,
        sol: &Sol,
        on: &[bool],
        diodes: &[usize],
        leakage: f64,
    ) -> Option<usize> {
        let (mut off_j, mut off_i) = (None, -self.abs_tol - leakage);
        let (mut on_j, mut on_v) = (None, 0.0);
        // Round-off of the currents of the consistent solve (A): KCL sums them, each rounded
        // to ε relative, so the off-state current of a diode is known to ε·max|i| at best.
        let i_res = OFF_CURRENT_ROUNDOFF
            * f64::EPSILON
            * sol.i().iter().fold(0.0_f64, |m, i| m.max(i.abs()));
        for &j in diodes {
            let v_f0 = self.forward_drop(j).unwrap_or(0.0);
            if on[j] && sol.i()[j] < off_i {
                (off_j, off_i) = (Some(j), sol.i()[j]);
            }
            let over = self.ev(sol, j) - v_f0;
            // The forward voltage of an off element is i·r_off: below r_off·i_res it is the
            // round-off of a current that is zero, not a forward bias.
            let min_over = self.abs_tol.max(self.off_resistance(j) * i_res);
            if !on[j] && over > min_over && over > on_v && self.gate_allows(t, j) {
                (on_j, on_v) = (Some(j), over);
            }
        }
        off_j.or(on_j)
    }

    /// Settles the diode and IGBT states at `t` (module docs) from the states `x`. With
    /// `reset` all diodes, IGBTs and thyristors start off. An IGBT may only turn on while its gate is
    /// high, a thyristor also if it is on in `on` at the call. Each round first holds every state (a current in a stiff loop drives its
    /// off-state voltage v = i·r_off and so turns on the diode that takes it over), then, if
    /// no diode or IGBT changes, relaxes the stiff off-state loops (whose emf may turn a
    /// diode on). Returns the solution and the states with the relaxed currents of the stiff
    /// loops.
    fn settle(&self, t: f64, x: &[f64], on: &mut [bool], reset: bool) -> Result<(Sol, Vec<f64>)> {
        for &j in &self.thyristors {
            self.latched[j].set(on[j]);
        }
        let settled = self.settle_diodes(t, x, on, reset);
        for &j in &self.thyristors {
            self.latched[j].set(false);
        }
        settled
    }

    /// [`Self::settle`] with the conducting thyristors in `latched`.
    fn settle_diodes(
        &self,
        t: f64,
        x: &[f64],
        on: &mut [bool],
        reset: bool,
    ) -> Result<(Sol, Vec<f64>)> {
        let diodes = &self.diodes;
        if reset {
            diodes.iter().for_each(|&j| on[j] = false);
        }
        let mut x = x.to_vec();
        let max_iter = 4 * diodes.len() + 4;
        for _ in 0..max_iter {
            let sol = self.consistent(t, &x, on, None)?;
            if let Some(j) = self.violating(t, &sol, on, diodes, 0.0) {
                on[j] = !on[j];
                continue;
            }
            let stiff = self.relaxation(on);
            if stiff.is_empty() {
                return Ok((sol, x));
            }
            let mut sol = self.consistent(t, &x, on, Some(&stiff))?;
            let mut leakage = 0.0;
            if !stiff.cuts.is_empty() {
                if self.join_currents(&stiff, &mut x, &sol) {
                    sol = self.consistent(t, &x, on, Some(&stiff))?;
                }
                // The leakage of the parts changes with the switch states, and the currents of the
                // inductors with it: a part of that goes through an element that has just turned on.
                leakage = self.leakage(&sol, on);
            }
            for (j, s) in self.state_of.iter().enumerate() {
                if let (true, Some(k)) = (stiff.elements[j] || stiff.in_cuts.contains(&j), s) {
                    x[*k] = sol.i()[j];
                }
            }
            match self.violating(t, &sol, on, diodes, leakage) {
                Some(j) => on[j] = !on[j],
                None => return Ok((sol, x)),
            }
        }
        Err(Error::NoConvergence {
            iterations: max_iter,
        })
    }

    /// Sum of the currents (A) of the switched elements in the off state in `sol`.
    fn leakage(&self, sol: &Sol, on: &[bool]) -> f64 {
        let elements = self.c.elements.iter().enumerate();
        elements
            .filter(|(j, e)| e.is_switched() && !on[*j])
            .map(|(j, _)| sol.i()[j].abs())
            .sum()
    }

    /// Makes the currents in the states `x` obey the laws of the stiff cut sets of `relax`: the surge of
    /// voltage that a violated law drives across the off-state elements moves flux until the law
    /// holds, Δi = L⁻¹·Cᵀ·λ (C the signs of the laws, λ the volt-seconds of the parts), so that the sums
    /// C·(i + Δi) are those of the relaxed solution `sol`, in which one element per law has taken the
    /// whole difference. After an event at a current zero this is a change of the leakage currents.
    /// False if there is nothing to change.
    fn join_currents(&self, relax: &Relaxation, x: &mut [f64], sol: &Sol) -> bool {
        let free = |j: usize| !relax.elements[j];
        let cuts: Vec<&CutLaw> = relax.cuts.iter().collect();
        let largest = sol.i().iter().fold(0.0_f64, |m, i| m.max(i.abs()));
        let laws: Vec<&CutLaw> = dependent_currents(&cuts, free)
            .into_iter()
            .map(|(q, _)| cuts[q])
            .collect();
        let n = laws.len();
        // Rows L⁻¹·Cᵀ per law: (state, change of its current per volt-second of the part).
        let moves: Vec<Vec<(usize, f64)>> = laws
            .iter()
            .map(|l| {
                let mut row: Vec<(usize, f64)> = Vec::new();
                for &(j, s) in l.terms.iter().filter(|t| free(t.0)) {
                    let e = &self.c.elements[j];
                    let group = self.mag.winding_of[j].map(|(g, _)| &self.mag.groups[g].elements);
                    match group {
                        _ if e.kind.is_inductor() => {
                            if let Some(k) = self.state_of[j] {
                                row.push((k, s / self.reactance(j, x[k])));
                            }
                        }
                        Some(g) => {
                            for &m in g.iter().filter(|&&m| free(m)) {
                                let k = self.mag.didt(m, |e| f64::from(u8::from(e == j)));
                                if let (Some(k), Some(state)) = (k, self.state_of[m]) {
                                    row.push((state, s * k));
                                }
                            }
                        }
                        None => {}
                    }
                }
                row
            })
            .collect();
        let sum = |l: &CutLaw, at: &dyn Fn(usize) -> f64| -> f64 {
            l.terms
                .iter()
                .filter(|t| free(t.0))
                .filter_map(|&(j, s)| Some(s * at(self.state_of[j]?)))
                .sum()
        };
        let mut a = vec![0.0; n * n];
        for (q, l) in laws.iter().enumerate() {
            for (p, row) in moves.iter().enumerate() {
                let at = |k: usize| row.iter().filter(|m| m.0 == k).map(|m| m.1).sum();
                a[q * n + p] = sum(l, &at);
            }
        }
        let change = |l: &CutLaw| -> f64 {
            let terms = l.terms.iter().filter(|t| free(t.0));
            terms
                .filter_map(|&(j, s)| Some(s * (sol.i()[j] - x[self.state_of[j]?])))
                .sum()
        };
        let b: Vec<f64> = laws.iter().map(|l| change(l)).collect();
        if b.iter().all(|b| b.abs() <= f64::EPSILON * largest) {
            return false;
        }
        // A singular matrix leaves the currents as they are: the consistent solution then gives those
        // of one element per law.
        let Ok(lambda) = Lu::factor_dense(a, n).and_then(|lu| lu.solve(&b)) else {
            return false;
        };
        for (row, f) in moves.iter().zip(&lambda) {
            for &(k, m) in row {
                x[k] += m * f;
            }
        }
        true
    }

    /// The inductors and transformer windings whose currents are bound by off-state elements in the
    /// switch states `on` (module docs, "Stiff off-state loops").
    fn relaxation(&self, on: &[bool]) -> Rc<Relaxation> {
        let mut known = self.stiff_cache.borrow_mut();
        if let Some((_, stiff)) = known.iter().find(|(o, _)| o.as_slice() == on) {
            return stiff.clone();
        }
        let none = self.tau_stiff <= 0.0;
        let elements = if none {
            vec![false; self.c.elements.len()]
        } else {
            self.find_stiff_elements(on)
        };
        let cuts = if none {
            Vec::new()
        } else {
            self.find_stiff_cuts(on, &elements)
        };
        let mut in_cuts: Vec<usize> = (cuts.iter().flat_map(|l| &l.terms))
            .flat_map(|&(j, _)| match self.mag.winding_of[j] {
                Some((g, _)) => self.mag.groups[g].elements.clone(),
                None => vec![j],
            })
            .collect();
        in_cuts.sort_unstable();
        in_cuts.dedup();
        let has_elements = elements.iter().any(|&s| s);
        let stiff = Rc::new(Relaxation {
            elements,
            has_elements,
            cuts,
            in_cuts,
        });
        if known.len() >= LU_CACHE_ENTRIES {
            known.clear();
        }
        known.push((on.to_vec(), stiff.clone()));
        stiff
    }

    /// The largest inductance (H) of the inductor or winding `j`: that of its steepest segment, for a
    /// winding the trace of the inductance matrix of its transformer.
    fn largest_inductance(&self, j: usize) -> Option<f64> {
        Some(match &self.c.elements[j].kind {
            ElementKind::Inductor { l, .. } => *l,
            ElementKind::SaturableInductor { flux, .. } => flux.largest_slope(),
            _ => {
                let grp = &self.mag.groups[self.mag.winding_of[j]?.0];
                (0..grp.n.len()).map(|k| grp.l(k, k)).sum()
            }
        })
    }

    /// The stiff cut sets of the switch states `on`: the laws of the parts of the circuit that only
    /// inductive elements, constant current sources and off-state elements connect to the rest, with a
    /// time constant below the limit. `loops` are the elements that are a stiff loop of their own.
    fn find_stiff_cuts(&self, on: &[bool], loops: &[bool]) -> Vec<CutLaw> {
        let laws = find_off_state_laws(self.c, &self.mag.refs, on);
        laws.into_iter()
            .filter(|(l, g)| {
                let free = l.terms.iter().filter(|t| !loops[t.0]);
                let inverse: f64 = (free.clone())
                    .filter_map(|t| self.largest_inductance(t.0))
                    .map(f64::recip)
                    .sum();
                free.count() > 1 && *g > 0.0 && *g <= self.tau_stiff * inverse
            })
            .map(|(l, _)| l)
            .collect()
    }

    /// The elements of [`Relaxation::elements`] from the graph of the circuit.
    fn find_stiff_elements(&self, on: &[bool]) -> Vec<bool> {
        let c = self.c;
        let mut stiff = vec![false; c.elements.len()];
        // Components of the conducting non-inductive elements.
        let mut comp: Vec<usize> = (0..=self.n_nodes).collect();
        for (j, e) in c.elements.iter().enumerate() {
            let conducts = match e.kind {
                // A VCVS and an amplifier output fix the voltage between their terminals. A
                // VCCS is a current source here; the cut test below handles the case in
                // which it acts as a conductance.
                ElementKind::Resistor { .. }
                | ElementKind::Capacitor { .. }
                | ElementKind::NonlinearCapacitor { .. }
                | ElementKind::VoltageSource(_)
                | ElementKind::Vcvs { .. }
                | ElementKind::OpAmp { .. } => true,
                _ => e.is_switched() && on[j],
            };
            if conducts {
                union(&mut comp, e.a.0, e.b.0);
            }
        }
        let roots: Vec<usize> = (0..=self.n_nodes).map(|n| find(&mut comp, n)).collect();
        for (j, e) in c.elements.iter().enumerate() {
            if !is_inductive(&e.kind) || roots[e.a.0] == roots[e.b.0] {
                continue;
            }
            // Bridge test: the other inductive elements do not join its terminals.
            let mut side = roots.clone();
            for (k, o) in c.elements.iter().enumerate() {
                if k != j && is_inductive(&o.kind) {
                    union(&mut side, o.a.0, o.b.0);
                }
            }
            let ra = find(&mut side, e.a.0);
            if ra == find(&mut side, e.b.0) {
                continue;
            }
            // A VCCS across the cut is a conductance (of either sign) when the cut voltage
            // reaches its control voltage: directly (control nodes on both sides, e.g. the
            // VCCS controlled by its own terminal voltage) or through another controlled
            // element that senses the cut voltage. Its g_m is not an off-state leakage: the
            // loop is an ordinary RL loop and keeps the trapezoidal rule.
            let mut across =
                |x: NodeId, y: NodeId| (find(&mut side, x.0) == ra) != (find(&mut side, y.0) == ra);
            let vccs_across = c
                .elements
                .iter()
                .any(|o| matches!(o.kind, ElementKind::Vccs { .. }) && across(o.a, o.b));
            if vccs_across
                && c.elements
                    .iter()
                    .any(|o| o.control_nodes().is_some_and(|[p, n]| across(p, n)))
            {
                continue;
            }
            // Conductance of the off-state elements across the cut.
            let mut g_cut = 0.0;
            for (k, o) in c.elements.iter().enumerate() {
                let r_off = match o.kind {
                    ElementKind::Switch { r_off, .. }
                    | ElementKind::Diode { r_off, .. }
                    | ElementKind::Igbt { r_off, .. }
                    | ElementKind::Thyristor { r_off, .. } => r_off,
                    _ => continue,
                };
                if !on[k] && (find(&mut side, o.a.0) == ra) != (find(&mut side, o.b.0) == ra) {
                    g_cut += 1.0 / r_off;
                }
            }
            // Upper bound of the loop inductance.
            let Some(l) = self.largest_inductance(j) else {
                continue;
            };
            stiff[j] = g_cut > 0.0 && l * g_cut <= self.tau_stiff;
        }
        stiff
    }

    /// Off-state resistance r_off (Ω) of a diode or IGBT; 0 for other kinds.
    fn off_resistance(&self, j: usize) -> f64 {
        match self.c.elements[j].kind {
            ElementKind::Diode { r_off, .. }
            | ElementKind::Igbt { r_off, .. }
            | ElementKind::Thyristor { r_off, .. } => r_off,
            _ => 0.0,
        }
    }

    /// Forward drop (V) of a sign-switched element: `v_f0` of a diode, `v_ce0` of an IGBT;
    /// `None` for other kinds.
    fn forward_drop(&self, j: usize) -> Option<f64> {
        self.drops[j].get()
    }

    /// Takes over new on-state parameters (element, r_on in Ω, v_f0 or v_ce0 in V). True if one changed:
    /// the factors of [`Self::consistent`] are dropped then, those of the steps are the caller's.
    fn set_on_state(&self, new: &[(usize, f64, f64)]) -> bool {
        let mut on_state = self.on_state.borrow_mut();
        let mut changed = false;
        for &(j, r_on, v) in new {
            if on_state[j] != Some((r_on, v)) {
                on_state[j] = Some((r_on, v));
                if self.drops[j].get().is_some() {
                    self.drops[j].set(Some(v));
                }
                changed = true;
            }
        }
        if changed {
            self.consistent_cache.borrow_mut().lu = FactorCache::default();
        }
        changed
    }

    /// State of the gate signal `gate` of element `j` on the step starting at `t` (s): that of
    /// the control loop if it sets this gate, else that of the fixed [`Pwm`].
    fn gate_on(&self, t: f64, j: usize, gate: &Pwm) -> bool {
        let control = self.control.borrow();
        control
            .as_ref()
            .and_then(|c| c.is_on(t, j))
            .unwrap_or_else(|| self.fixed_gate_on(t + 1e-7 * gate.period(), j, gate))
    }

    /// [`Pwm::is_on`] of the gate signal `gate` of element `j`, which is evaluated once between two
    /// edges.
    fn fixed_gate_on(&self, t: f64, j: usize, gate: &Pwm) -> bool {
        let (from, to, state) = self.gate_states[j].get();
        if from <= t && t < to {
            return state;
        }
        let state = gate.is_on(t);
        // Without the instants near the edges, whose times are rounded.
        let near = 1e-8 * gate.period();
        let edge = gate.next_edge(t - near);
        self.gate_states[j].set((t, edge - near, state));
        state
    }

    /// False for an IGBT whose gate is low on the step starting at `t` (s), and for a thyristor whose
    /// gate is low and that did not conduct before.
    fn gate_allows(&self, t: f64, j: usize) -> bool {
        match &self.c.elements[j].kind {
            ElementKind::Igbt { gate, .. } => self.gate_on(t, j, gate),
            ElementKind::Thyristor { gate, .. } => {
                self.latched[j].get() || self.gate_on(t, j, gate)
            }
            _ => true,
        }
    }

    /// Sign-change indicator of diode or IGBT `j` in its current state on the step starting
    /// at `t` (s): positive while the state is consistent (on: i + abs_tol, off:
    /// v_f0 + abs_tol − v_ak). `None` for other kinds and for an IGBT with its gate low.
    fn indicator(&self, t: f64, sol: &Sol, j: usize, on: bool) -> Option<f64> {
        let v_f0 = self.forward_drop(j)?;
        if !on && !self.gate_allows(t, j) {
            return None;
        }
        Some(if on {
            sol.i()[j] + self.abs_tol
        } else {
            v_f0 + self.abs_tol - self.ev(sol, j)
        })
    }

    /// Earliest diode/IGBT sign change in a step from `s0` (at `t`, s) to `s1`: (fraction of
    /// the step, element).
    fn crossing(&self, t: f64, s0: &Sol, s1: &Sol, on: &[bool]) -> Option<(f64, usize)> {
        let mut best: Option<(f64, usize)> = None;
        let abs_tol = self.abs_tol;
        let i1 = s1.i();
        for &j in &self.diodes {
            let st = on[j];
            if st {
                let g1 = i1[j] + abs_tol;
                if g1 < 0.0 {
                    let g0 = s0.i()[j] + abs_tol;
                    let frac = if g0 > 0.0 { g0 / (g0 - g1) } else { 0.0 };
                    if best.is_none_or(|(f, _)| frac < f) {
                        best = Some((frac, j));
                    }
                }
            } else if let Some(v_f0) = self.forward_drop(j) {
                let g1 = v_f0 + abs_tol - self.ev(s1, j);
                if g1 < 0.0 && self.gate_allows(t, j) {
                    let g0 = v_f0 + abs_tol - self.ev(s0, j);
                    let frac = if g0 > 0.0 { g0 / (g0 - g1) } else { 0.0 };
                    if best.is_none_or(|(f, _)| frac < f) {
                        best = Some((frac, j));
                    }
                }
            }
        }
        best
    }

    /// Shortest distance (s) from the step start (`s0` at `t`, s) at which a step can resolve
    /// the sign change of the on-state current of diode/IGBT `j` in a step of length `ht` (s)
    /// to `s1`; 0 when `j` is off (a voltage indicator has no such limit).
    ///
    /// The trapezoidal companion of a capacitor injects the current (2C/h)·v into its nodes;
    /// KCL cancels these large terms, so every current of a step of length h carries a
    /// round-off error of about ε·Σ 4·C·|v|/h (the companion current and its history term,
    /// each rounded to ε relative; Vlach & Singhal, ch. 13, companion models), summed over
    /// the capacitors with |v| the larger terminal potential. A step of length δ to a
    /// crossing changes the current indicator by |ġ|·δ (ġ its slope over this step), so the
    /// sign change is resolved only for |ġ|·δ ≥ ε·K/δ, i.e. δ ≥ √(ε·K/|ġ|). Shorter steps
    /// only see round-off: their indicator does not cross, and the location would retake
    /// ever shorter steps that each add that round-off to the trapezoidal history (which the
    /// rule carries on undamped) and leave a period map with jumps of that size.
    fn current_resolution(
        &self,
        t: f64,
        s0: &Sol,
        s1: &Sol,
        ht: f64,
        on: &[bool],
        j: usize,
    ) -> f64 {
        if !on[j] {
            return 0.0;
        }
        let (Some(g0), Some(g1)) = (
            self.indicator(t, s0, j, true),
            self.indicator(t, s1, j, true),
        ) else {
            return 0.0;
        };
        let slope = (g1 - g0).abs() / ht;
        let k: f64 = self
            .c
            .elements
            .iter()
            .map(|e| {
                let c = match &e.kind {
                    ElementKind::Capacitor { c, .. } => *c,
                    ElementKind::NonlinearCapacitor { charge, .. } => charge.largest_slope(),
                    _ => return 0.0,
                };
                4.0 * c * s0.volt(e.a).abs().max(s0.volt(e.b).abs())
            })
            .sum();
        if slope > 0.0 && slope.is_finite() {
            (f64::EPSILON * k / slope).sqrt()
        } else {
            0.0
        }
    }

    /// Diodes/IGBTs not in `flips` that are as close to a state change in `sol` (on the step
    /// starting at `t`, s) as the elements in `flips` in the same state: sign-change indicator
    /// ([`Self::indicator`]) below the largest indicator of those (or 0) plus abs_tol/2.
    fn marginal(&self, t: f64, sol: &Sol, on: &[bool], flips: &[usize]) -> Vec<usize> {
        let level = |st: bool| {
            flips
                .iter()
                .filter(|&&j| on[j] == st)
                .filter_map(|&j| self.indicator(t, sol, j, st))
                .fold(0.0_f64, f64::max)
                + 0.5 * self.abs_tol
        };
        let (lv_on, lv_off) = (level(true), level(false));
        self.diodes
            .iter()
            .copied()
            .filter(|&j| {
                let st = on[j];
                !flips.contains(&j)
                    && self
                        .indicator(t, sol, j, st)
                        .is_some_and(|g| g < if st { lv_on } else { lv_off })
            })
            .collect()
    }

    /// Switches follow their gate; an IGBT with its gate low turns off (with the gate high
    /// [`Self::settle`] decides).
    fn set_gates(&self, t: f64, on: &mut [bool]) {
        for (j, e) in self.c.elements.iter().enumerate() {
            match &e.kind {
                ElementKind::Switch { gate, .. } => on[j] = self.gate_on(t, j, gate),
                ElementKind::Igbt { gate, .. } if !self.gate_on(t, j, gate) => on[j] = false,
                _ => {}
            }
        }
    }

    fn next_gate_edge(&self, t: f64) -> f64 {
        let control = self.control.borrow();
        // The edge found before stays the next one until `t` comes within the resolution of
        // `Pwm::next_edge` of it.
        if t + 1e-9 * self.longest_gate >= self.next_edge.get() {
            let controlled = |j: usize| control.as_ref().is_some_and(|c| c.controls(j));
            let edge = self
                .c
                .elements
                .iter()
                .enumerate()
                .filter(|&(j, _)| !controlled(j))
                .filter_map(|(_, e)| e.gate().map(|g| g.next_edge(t)))
                .fold(f64::INFINITY, f64::min);
            self.next_edge.set(edge);
        }
        let controlled = control
            .as_ref()
            .map_or(f64::INFINITY, |c| c.next_gate_edge(t));
        self.next_edge.get().min(controlled)
    }

    /// Next sampling instant of the control loop (s); +∞ without one.
    fn next_sample(&self) -> f64 {
        self.control
            .borrow()
            .as_ref()
            .map_or(f64::INFINITY, LoopState::next_sample)
    }

    /// Runs the control loop at `t` (s) with the solution `sol` right before `t`
    /// ([`LoopState::process`]). True when the gate states have to be set again.
    fn control(
        &self,
        t: f64,
        first: bool,
        sol: &Sol,
        controller: &mut Option<&mut dyn Controller>,
    ) -> Result<bool> {
        match (self.control.borrow_mut().as_mut(), controller) {
            (Some(state), Some(ctl)) => {
                state.process(t, first, &mut **ctl, &|i| self.measured(sol, i))
            }
            _ => Ok(false),
        }
    }

    /// Value of an input of the control loop in the solution `sol` (V, A or °C).
    fn measured(&self, sol: &Sol, i: Input) -> f64 {
        match i {
            Input::Voltage(a, b) => sol.volt(a) - sol.volt(b),
            Input::Current(j) => sol.i()[j],
            Input::Temperature(k) => self.t_j.map_or(f64::NAN, |t| t.borrow()[k]),
        }
    }

    /// Whether a comparator of the control loop has to change at `t` (s) with the solution `sol`.
    fn comparator_due(&self, t: f64, sol: &Sol) -> bool {
        let control = self.control.borrow();
        control
            .as_ref()
            .is_some_and(|c| c.has_comparators() && c.comparator_due(t, &|i| self.measured(sol, i)))
    }

    /// The first change of a comparator in the step from `s0` at `t` (s) to `s1` after `ht` (s):
    /// (time from the step start in s, resolution of the event times in s).
    fn comparator_crossing(&self, t: f64, ht: f64, s0: &Sol, s1: &Sol) -> Option<(f64, f64)> {
        let control = self.control.borrow();
        let c = control.as_ref().filter(|c| c.has_comparators())?;
        let frac = c.crossing(t, ht, &|i| self.measured(s0, i), &|i| self.measured(s1, i))?;
        Some((frac * ht, c.resolution()))
    }

    /// dx/dt of state element `j` from a consistent solution: i/C of a capacitor, v/L of
    /// an inductor, L⁻¹·y of a transformer winding (y = v − R·i of all its windings).
    fn derivative(&self, sol: &Sol, j: usize) -> f64 {
        match &self.c.elements[j].kind {
            k if k.is_capacitor() => sol.i()[j] / self.reactance(j, self.ev(sol, j)),
            k if k.is_inductor() => self.ev(sol, j) / self.reactance(j, sol.i()[j]),
            _ => self.mag.didt(j, |e| self.y_of(sol, e)).unwrap_or(0.0),
        }
    }

    /// y = k·dx/dt of a reactive element from a solution: capacitor current, inductor
    /// voltage, inductive voltage v − R·i of a transformer winding.
    fn y_of(&self, sol: &Sol, j: usize) -> f64 {
        let e = &self.c.elements[j];
        match &e.kind {
            k if k.is_inductor() => self.ev(sol, j),
            _ => match e.winding_r_i0() {
                Some((r, _)) => self.ev(sol, j) - r * sol.i()[j],
                None => sol.i()[j],
            },
        }
    }
}

/// Factors of the step systems: key (step length bits, rule of the non-stiff rows, switch states,
/// segments of the non-linear elements).
type StepFactors = FactorCache<(u64, StepMethod, SwitchKey, Vec<usize>)>;

/// Maximum number of retakes of a step to the change of a comparator of the control loop (count).
const MAX_COMPARATOR_REFINEMENTS: usize = 20;

/// Relative violation of a capacitor-loop law above which the start state counts as
/// inconsistent and the charges are redistributed (dimensionless; rounding of a consistent
/// state is about 1e-16).
const LOOP_LAW_TOL: f64 = 1e-9;

/// Length of the backward-Euler step that redistributes the charges of an inconsistent
/// state, as a fraction of h_max (dimensionless; [`Engine::redistribute`]).
const JUMP_STEP_FRACTION: f64 = 1e-9;

/// A jump of a source in a capacitor loop that lies within this fraction of h_max of a gate
/// edge, a period start or the end of the run is taken at that breakpoint (dimensionless):
/// edges that are meant to coincide differ by rounding, and a step between them would have
/// that length.
const JUMP_SNAP_FRACTION: f64 = 1e-9;

type ConsistentKey = (Vec<bool>, bool, Vec<usize>);

/// Assembly and factors of the consistent solutions ([`Engine::consistent`]): one system per
/// number of extra unknowns (its pattern and symbolic analysis are kept), factors keyed by
/// (switch states, whether their stiff off-state loops are relaxed, segments of the non-linear elements
/// if there are laws of capacitor loops or inductor cut sets). The matrix depends on nothing else (states, time and
/// sources enter only the right-hand side).
#[derive(Default)]
struct ConsistentCache {
    systems: Vec<(usize, MnaSystem)>,
    lu: FactorCache<ConsistentKey>,
    inputs: Vec<f64>,
    work: Vec<f64>,
    y: Vec<f64>,
}

/// Step k of the ladder h_max·2^(−k/2) in s (k ≥ 0). Even and odd k are computed from h_max
/// and h_max/√2 by exact powers of two, so that rung k + 2 is exactly half of rung k (the
/// step-doubling half step of a ladder step is again a ladder step).
fn ladder_step(k: u32, h_max: f64) -> f64 {
    let base = if k.is_multiple_of(2) {
        h_max
    } else {
        h_max * std::f64::consts::FRAC_1_SQRT_2
    };
    base * 2f64.powi(-((k / 2) as i32))
}

/// The largest step of the ladder [`ladder_step`] that is at most `h` (s); h_max for
/// `h` ≥ h_max, 0 for `h` ≤ 0 or NaN (module docs, "Factor reuse").
fn ladder_floor(h: f64, h_max: f64) -> f64 {
    if h >= h_max {
        return h_max;
    }
    if h.is_nan() || h <= 0.0 {
        return 0.0;
    }
    // Estimate from the logarithm, then correct its rounding.
    let mut k = (2.0 * (h_max / h).log2()).ceil().clamp(0.0, 4096.0) as u32;
    while k > 0 && ladder_step(k - 1, h_max) <= h {
        k -= 1;
    }
    while ladder_step(k, h_max) > h {
        k += 1;
    }
    ladder_step(k, h_max)
}

/// Progress of a running simulation, passed to the caller's observer after every accepted
/// time step of [`Circuit::switching_transient_observed`],
/// [`super::periodic_steady_state_observed`] and
/// [`super::templates::simulate_periodic_observed`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Progress {
    /// Time of the accepted step within the current integration run, in s (absolute time of
    /// the run, from its `t_start`; a periodic run restarts at 0 s every period).
    pub t: f64,
    /// Total simulated time since the call started, in s (≥ 0, non-decreasing over the whole
    /// call: summed over all period integrations, including finite-difference, line-search
    /// and check periods).
    pub t_simulated: f64,
    /// Index of the current one-period integration (count, from 0; 0 for a plain transient).
    pub period: usize,
    /// Newton shooting iterations completed so far (count; 0 for brute force and a plain
    /// transient).
    pub shooting_iteration: usize,
    /// Accepted steps of the current integration run (count).
    pub steps_accepted: usize,
}

/// Answer of a progress observer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Control {
    /// Keep simulating.
    Continue,
    /// Stop now; the call returns [`Error::Cancelled`].
    Stop,
}

fn too_many_values(max_values: usize) -> Error {
    Error::InvalidParameter(format!(
        "the waveforms of this run need more than {max_values} stored values: allow larger steps, \
         shorten the run or record less of it"
    ))
}

impl Circuit {
    /// Adaptive-step transient of a circuit that may contain switches and diodes, from
    /// `opts.t_start` to `opts.t_stop` (s); see the module `switching` docs for events and step
    /// control.
    ///
    /// `x0` is the initial state per [`SwitchingResult::state_elements`] (capacitor voltages in
    /// V, inductor and transformer winding currents in A); `None` takes `v0`/`i0` of the
    /// elements. Diode states at the
    /// start are settled from all-off; no event is reported at `t_start`.
    ///
    /// Errors: [`Error::InvalidParameter`] for invalid circuit, options or `x0` length, or more
    /// than [`MAX_SWITCHING_STEPS`] steps or [`MAX_RECORDED_VALUES`] stored values (before the
    /// first step if (t_stop − t_start)/h_max already needs more); [`Error::StepTooSmall`] when the error control needs
    /// h < `h_min`; [`Error::SingularMatrix`] (e.g. a floating node, a loop of voltage sources,
    /// a capacitor loop that closes through an ideal on-state switch; a loop of capacitors
    /// and voltage sources alone is solved, module docs, "Capacitor loops");
    /// [`Error::NonFinite`]; [`Error::NoConvergence`] if diode states do not settle at an
    /// event.
    pub fn switching_transient(
        &self,
        opts: &SwitchingOptions,
        x0: Option<&[f64]>,
    ) -> Result<SwitchingResult> {
        self.switching_transient_observed(opts, x0, &mut |_| Control::Continue)
    }

    /// DC operating point of a switched circuit at time `t` (s), as a start state for
    /// [`Circuit::switching_transient`]: capacitors open, inductors shorted, independent
    /// sources at their value at `t`, controlled switches in their gate state on the step
    /// starting at `t`, diodes and IGBTs settled from all-off as at an event (module docs),
    /// with hysteresis `abs_tol` (V or A, finite, > 0; use the run's
    /// [`SwitchingOptions::abs_tol`]). Returns x per [`SwitchingResult::state_elements`]:
    /// capacitor voltages v_a − v_b (V) and inductor currents a → b (A). Passed as `x0`, the
    /// run starts in equilibrium: with constant sources and gates nothing moves (no start
    /// transient), unlike the element initial values `v0`/`i0` (SPICE UIC).
    ///
    /// Errors: [`Error::InvalidParameter`] for an invalid circuit, `t` or `abs_tol`;
    /// [`Error::SingularMatrix`] for a node without a DC path (e.g. reached only through
    /// capacitors) or a loop of voltage sources, inductors and ideal on-switches;
    /// [`Error::NoConvergence`] if the diode states do not settle; [`Error::NonFinite`].
    pub fn switching_dc_state(&self, t: f64, abs_tol: f64) -> Result<Vec<f64>> {
        self.validate()?;
        if !t.is_finite() || !(abs_tol.is_finite() && abs_tol > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "switching_dc_state: t = {t} s must be finite, abs_tol = {abs_tol} > 0"
            )));
        }
        let (eng, state_elements) = Engine::new(self, abs_tol, true);
        let mut on = vec![false; self.elements.len()];
        eng.set_gates(t, &mut on);
        let (sol, _) = eng.settle(t, &[], &mut on, true)?;
        let x: Vec<f64> = state_elements
            .iter()
            .map(|&j| {
                if self.elements[j].kind.is_capacitor() {
                    eng.ev(&sol, j)
                } else {
                    sol.i()[j]
                }
            })
            .collect();
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite("DC operating point".into()));
        }
        Ok(x)
    }

    /// The equations dx/dt = A·x + b (x per [`SwitchingResult::state_elements`]) while the switched
    /// elements are in the states `on` (one entry per element) and the non-linear elements in the
    /// `segments` of their characteristics (one entry each, in element order), with the sources at
    /// t = 0.
    ///
    /// Errors: those of a consistent solution of this switch state.
    pub(super) fn state_equations(
        &self,
        on: &[bool],
        segments: &[usize],
        abs_tol: f64,
    ) -> Result<StateEquations> {
        let (mut eng, states) = Engine::new(self, abs_tol, false);
        eng.fixed_segments = Some(segments.to_vec());
        let n = states.len();
        let rates = |x: &[f64]| -> Result<Vec<f64>> {
            let sol = eng.consistent(0.0, x, on, None)?;
            Ok(states.iter().map(|&j| eng.derivative(&sol, j)).collect())
        };
        let mut x = vec![0.0; n];
        let b = rates(&x)?;
        let mut a = vec![0.0; n * n];
        for k in 0..n {
            x[k] = 1.0;
            for (i, (r, b)) in rates(&x)?.iter().zip(&b).enumerate() {
                a[i * n + k] = r - b;
            }
            x[k] = 0.0;
        }
        let mut laws = Vec::new();
        let mut add = |terms: &mut dyn Iterator<Item = (usize, f64)>| {
            let mut row = vec![0.0; n];
            for (j, y) in terms {
                if let Some(k) = eng.state_of[j] {
                    row[k] = y;
                }
            }
            laws.push(row);
        };
        if let Some(l) = eng.laws.get() {
            for l in &l.loops {
                add(&mut l.caps.iter().copied());
            }
            let cuts: Vec<&CutLaw> = l.cuts.iter().collect();
            for (q, _) in dependent_currents(&cuts, |_| true) {
                add(&mut l.cuts[q].terms.iter().copied());
            }
        }
        Ok(StateEquations { a, b, laws })
    }

    /// The linear equations of the switch states `on` and `segments` as in [`Self::state_equations`], with
    /// the independent source `input` (element index) as u.
    ///
    /// Errors: those of a consistent solution of this switch state.
    pub(super) fn piece_equations(
        &self,
        on: &[bool],
        segments: &[usize],
        abs_tol: f64,
        input: Option<usize>,
    ) -> Result<PieceEquations> {
        type Solved = (Vec<f64>, Vec<f64>);
        let solve_with = |eng: &Engine, states: &[usize], unit: Option<usize>| -> Result<Solved> {
            let mut x = vec![0.0; states.len()];
            if let Some(k) = unit {
                x[k] = 1.0;
            }
            let sol = eng.consistent(0.0, &x, on, None)?;
            let rates = states.iter().map(|&j| eng.derivative(&sol, j)).collect();
            Ok((rates, sol.values))
        };
        let solve = |c: &Circuit, unit: Option<usize>| -> Result<Solved> {
            let (mut eng, states) = Engine::new(c, abs_tol, false);
            eng.fixed_segments = Some(segments.to_vec());
            solve_with(&eng, &states, unit)
        };
        // Without the sources, whose values would only add rounding.
        let mut silent = self.clone();
        for e in &mut silent.elements {
            if let ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) = &mut e.kind {
                *w = Waveform::Dc { value: 0.0 };
            }
        }
        let (mut eng, states) = Engine::new(&silent, abs_tol, false);
        eng.build_maps = false;
        eng.fixed_segments = Some(segments.to_vec());
        let zero = solve_with(&eng, &states, None)?;
        let less = |a: Solved| -> Solved {
            let minus = |a: Vec<f64>, b: &[f64]| a.iter().zip(b).map(|(a, b)| a - b).collect();
            (minus(a.0, &zero.0), minus(a.1, &zero.1))
        };
        let n = zero.0.len();
        let mut a = vec![0.0; n * n];
        let mut columns = Vec::with_capacity(n);
        for k in 0..n {
            let (rates, values) = less(solve_with(&eng, &states, Some(k))?);
            for (i, r) in rates.into_iter().enumerate() {
                a[i * n + k] = r;
            }
            columns.push(values);
        }
        drop(eng);
        let (mut b, mut d) = (Vec::new(), Vec::new());
        if let Some(j) = input {
            let mut with = |w: Waveform| -> Result<Solved> {
                if let ElementKind::VoltageSource(v) | ElementKind::CurrentSource(v) =
                    &mut silent.elements[j].kind
                {
                    *v = w;
                }
                Ok(less(solve(&silent, None)?))
            };
            let value = with(Waveform::Dc { value: 1.0 })?;
            let slope = with(Waveform::Pwl {
                points: vec![(0.0, 0.0), (1.0, 1.0)],
            })?;
            b = value.0.into_iter().zip(slope.0).collect();
            d = value.1.into_iter().zip(slope.1).collect();
        }
        Ok(PieceEquations {
            a,
            c: columns,
            b,
            d,
        })
    }

    /// Values z (as in [`PieceEquations`]) and the derivatives dx/dt of the states of the consistent solution
    /// at `t` (s) with the states `x`, the switch states `on` and the `segments` of the characteristics.
    pub(super) fn solution(
        &self,
        t: f64,
        x: &[f64],
        on: &[bool],
        segments: &[usize],
        abs_tol: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let (mut eng, states) = Engine::new(self, abs_tol, false);
        eng.fixed_segments = Some(segments.to_vec());
        let sol = eng.consistent(t, x, on, None)?;
        let rates = states.iter().map(|&j| eng.derivative(&sol, j)).collect();
        Ok((sol.values, rates))
    }

    /// Values z (as in [`PieceEquations`]) and the derivatives dx/dt of the states at the point `k` of the
    /// waveforms `res` of this circuit, all recorded.
    pub(super) fn point(&self, res: &SwitchingResult, k: usize) -> (Vec<f64>, Vec<f64>) {
        let (eng, states) = Engine::new(self, res.abs_tol, false);
        let mut sol = Sol::new(self.node_count(), self.elements.len());
        let waves = res.node_voltages.iter().chain(&res.element_currents);
        for (v, w) in sol.values.iter_mut().zip(waves) {
            *v = w[k];
        }
        let rates = states.iter().map(|&j| eng.derivative(&sol, j)).collect();
        (sol.values, rates)
    }

    /// [`Circuit::switching_transient`] with a progress observer: `observer` is called after
    /// every accepted step with its [`Progress`] (here `period` = `shooting_iteration` = 0 and
    /// `t_simulated` = t − `opts.t_start`). Returning [`Control::Stop`] ends the run with
    /// [`Error::Cancelled`]. The observer runs on the caller's thread; the core keeps no
    /// state between calls.
    ///
    /// Errors: those of [`Circuit::switching_transient`], plus [`Error::Cancelled`].
    pub fn switching_transient_observed(
        &self,
        opts: &SwitchingOptions,
        x0: Option<&[f64]>,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<SwitchingResult> {
        let setup = RunSetup {
            restrict_outputs: true,
            ..RunSetup::default()
        };
        let run = self.run_switching(opts, x0, setup, observer, MAX_RECORDED_VALUES)?;
        Ok(run.waveforms)
    }

    /// [`Circuit::switching_transient_observed`] that keeps only the waveforms of `recording`; the
    /// others are empty in the result. The steps, the events and the final state are the same. The
    /// limit [`MAX_RECORDED_VALUES`] counts the kept waveforms only, so a run can be longer.
    ///
    /// Calculations that need every waveform ([`super::losses`], [`super::transformer_losses`],
    /// [`super::detailed::DetailWindow`], [`super::thermal_run::periodic_junction_temperature`]) return an error for such a result.
    ///
    /// Errors: those of [`Circuit::switching_transient_observed`]; [`Error::InvalidParameter`] for a
    /// node or an element that the circuit does not have.
    pub fn switching_transient_recorded(
        &self,
        opts: &SwitchingOptions,
        x0: Option<&[f64]>,
        recording: &Recording,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<SwitchingResult> {
        let setup = RunSetup {
            recording: Some(recording),
            restrict_outputs: true,
            ..RunSetup::default()
        };
        let run = self.run_switching(opts, x0, setup, observer, MAX_RECORDED_VALUES)?;
        Ok(run.waveforms)
    }

    /// [`Circuit::switching_transient_observed`] in closed loop: `controller` reads the inputs
    /// of `control` at its sampling instants and sets the duty cycles of its gates (see
    /// [`super::control`] for sampling, delay and PWM). The other gates follow their [`Pwm`]
    /// as before, and `x0`, `opts` and `observer` are those of the open-loop run.
    ///
    /// A sample at `opts.t_stop` is not taken (it could not act any more).
    ///
    /// Errors: those of [`Circuit::switching_transient_observed`] and of
    /// [`ControlLoop::validate`]; the error of the controller, unchanged;
    /// [`Error::NonFinite`] for a duty that is NaN or infinite.
    pub fn switching_transient_controlled(
        &self,
        opts: &SwitchingOptions,
        x0: Option<&[f64]>,
        control: &ControlLoop,
        controller: &mut dyn Controller,
        observer: &mut dyn FnMut(Progress) -> Control,
    ) -> Result<ControlledResult> {
        let setup = RunSetup {
            control: Some((control, controller)),
            ..RunSetup::default()
        };
        let run = self.run_switching(opts, x0, setup, observer, MAX_RECORDED_VALUES)?;
        Ok(ControlledResult {
            waveforms: run.waveforms,
            trace: run.trace,
        })
    }

    /// Most time points a run that keeps at most `max_values` waveform values may record.
    ///
    /// Errors: [`Error::InvalidParameter`] if steps of `opts.h_max`, the longest allowed, already
    /// exceed that number or [`MAX_SWITCHING_STEPS`], or the samples of `control` the values.
    fn recording_limit(
        &self,
        opts: &SwitchingOptions,
        control: Option<&ControlLoop>,
        recording: &Recording,
        max_values: usize,
    ) -> Result<usize> {
        let span = opts.t_stop - opts.t_start;
        if span / opts.h_max > MAX_SWITCHING_STEPS as f64 {
            return Err(Error::InvalidParameter(format!(
                "(t_stop - t_start) / h_max = {:.3e} steps, more than {MAX_SWITCHING_STEPS}: raise \
                 h_max or shorten the run",
                span / opts.h_max
            )));
        }
        let max_points = max_values / (1 + recording.nodes.len() + recording.elements.len());
        let recorded = opts.t_stop - opts.t_start.max(opts.record_from);
        let samples = control.map_or(0.0, |c| {
            span / c.t_sample * (1 + c.inputs.len() + c.outputs.len() + c.drives.len()) as f64
        });
        if recorded / opts.h_max > max_points as f64 || samples > max_values as f64 {
            return Err(too_many_values(max_values));
        }
        Ok(max_points)
    }

    /// The step loop of all runs, which keeps at most `max_values` waveform values.
    pub(super) fn run_switching(
        &self,
        opts: &SwitchingOptions,
        x0: Option<&[f64]>,
        setup: RunSetup<'_, '_>,
        observer: &mut dyn FnMut(Progress) -> Control,
        max_values: usize,
    ) -> Result<Run> {
        let RunSetup {
            control,
            mut on_state,
            mut cache,
            recording,
            after,
            before,
            t_j,
            restrict_outputs,
        } = setup;
        self.validate()?;
        opts.validate()?;
        let ne = self.elements.len();
        let recording = recording.map_or_else(|| Recording::all(self), Recording::clone);
        recording.validate(self)?;
        let max_points =
            self.recording_limit(opts, control.as_ref().map(|c| c.0), &recording, max_values)?;
        let (mut eng, state_elements) = Engine::new(self, opts.abs_tol, false);
        eng.tau_stiff = STIFF_TIME_CONSTANT_FRACTION * opts.h_max;
        let mut known_steps = None;
        if let Some(cache) = cache.as_deref_mut() {
            eng.use_cache(cache);
            known_steps = cache.step.take();
        }
        let mut controller = None;
        if let Some((spec, ctl)) = control {
            let devices = t_j.map_or(&[][..], |t| t.0);
            let state = LoopState::new(spec, self, devices, opts.t_start, max_values)?;
            eng.control = RefCell::new(Some(state));
            eng.t_j = t_j.map(|t| t.1);
            controller = Some(ctl);
        } else if restrict_outputs && cache.is_none() {
            eng.restrict_outputs(&recording, opts.record_from <= opts.t_stop);
        }
        let ns = state_elements.len();
        let mut x: Vec<f64> = match x0 {
            Some(x0) if x0.len() == ns && x0.iter().all(|v| v.is_finite()) => x0.to_vec(),
            Some(_) => {
                return Err(Error::InvalidParameter(format!(
                    "x0 must have {ns} finite entries (V or A)"
                )))
            }
            None => state_elements
                .iter()
                .map(|&j| self.elements[j].initial_state().unwrap_or(0.0))
                .collect(),
        };

        // Sources without jumps or kinks (their edges are not breakpoints): needed for SDIRK4
        // steps and the cubic output (module docs).
        let smooth_sources = self.elements.iter().all(|e| match &e.kind {
            ElementKind::VoltageSource(w) | ElementKind::CurrentSource(w) => w.is_smooth(),
            _ => true,
        });
        let mut t = opts.t_start;
        let mut on = vec![false; ne];
        if let Some(known) = before.or(after.map(|a| a.on.as_slice())) {
            for &j in &eng.thyristors {
                on[j] = known[j];
            }
        }
        eng.set_gates(t, &mut on);
        let mut sol;
        (sol, x) = eng.settle(t, &x, &mut on, true)?;
        // Coincidence window of source jumps and other breakpoints (s).
        let snap = |t: f64| (JUMP_SNAP_FRACTION * opts.h_max).max(4.0 * f64::EPSILON * t.abs());
        // The last source jump of a capacitor loop that was taken (s): not a breakpoint again.
        let mut last_jump = f64::NEG_INFINITY;
        let jump0 = eng.next_loop_source_jump(t - snap(t));
        let start_jump = jump0 <= t + snap(t);
        if start_jump {
            // A jump at the start: the run starts from the right limit of the sources.
            let shift = Engine::jump_side(t, opts.h_max).max(2.0 * (jump0 - t).abs());
            eng.source_shift.set(shift);
            // Every jump up to the right limit is taken with it.
            last_jump = t + shift;
            (sol, x) = eng.settle(t, &x, &mut on, true)?;
        }
        let start_redistributed = eng.loop_residual.get() > LOOP_LAW_TOL;
        if start_redistributed {
            // The start state violates a capacitor-loop law: the charges redistribute at once.
            x = eng.redistribute(t, &x, &on, opts.h_max)?;
            (sol, x) = eng.settle(t, &x, &mut on, true)?;
        }
        if eng.control(t, true, &sol, &mut controller)? {
            // A result without delay sets the duty of the period that starts here.
            eng.set_gates(t, &mut on);
            (sol, x) = eng.settle(t, &x, &mut on, true)?;
        }
        if let Some(c) = eng.control.borrow_mut().as_mut() {
            c.start_comparators(t, &|i| eng.measured(&sol, i));
        }
        let mut res = SwitchingResult {
            times: Vec::new(),
            node_voltages: vec![Vec::new(); eng.n_nodes],
            element_currents: vec![Vec::new(); ne],
            on_states: vec![Vec::new(); ne],
            events: Vec::new(),
            state_elements: state_elements.clone(),
            final_state: Vec::new(),
            steps_accepted: 0,
            steps_rejected: 0,
            steps_sdirk: 0,
            smooth_sources,
            late_events: 0,
            start_redistributed,
            abs_tol: opts.abs_tol,
            factorizations: 0,
            linear_solves: 0,
            matrix_dim: eng.n_nodes + eng.nb,
            nnz_lu: 0,
        };
        // Flatten BTreeSets once so `record` iterates contiguous slices on every accepted step.
        let rec_nodes: Vec<usize> = recording.nodes.iter().copied().collect();
        let rec_elems: Vec<usize> = recording.elements.iter().copied().collect();
        let rec_switches: Vec<usize> = rec_elems
            .iter()
            .copied()
            .filter(|&j| self.elements[j].is_switched())
            .collect();
        // No step is longer than h_max, so at least this many points are recorded: reserve
        // them (the waveforms otherwise grow by repeated reallocation).
        let min_points = (opts.t_stop - opts.t_start.max(opts.record_from)) / opts.h_max;
        if min_points >= 1.0 {
            let n = (min_points.ceil() as usize).min(max_points) + 1;
            res.times.reserve(n);
            for &k in &rec_nodes {
                res.node_voltages[k].reserve(n);
            }
            for &j in &rec_elems {
                res.element_currents[j].reserve(n);
            }
            for &j in &rec_switches {
                res.on_states[j].reserve(n);
            }
        }
        let record = |res: &mut SwitchingResult, t: f64, sol: &Sol, on: &[bool]| {
            if t < opts.record_from {
                return;
            }
            res.times.push(t);
            let (v, i) = (sol.v(), sol.i());
            for &k in &rec_nodes {
                res.node_voltages[k].push(v[k]);
            }
            for &j in &rec_elems {
                res.element_currents[j].push(i[j]);
            }
            for &j in &rec_switches {
                res.on_states[j].push(on[j]);
            }
        };
        // The changes from the end of the run that this one continues, as at a period start within a run.
        let mut changed = true;
        if let Some(end) = after {
            record(&mut res, t, &end.sol, &end.on);
            push_events(&mut res, &eng, t, &end.sol, &end.on, &sol, &on, opts);
            changed = on != end.on || start_jump || start_redistributed;
        }
        if changed {
            record(&mut res, t, &sol, &on);
        }

        // Integration history and LTE data of the current segment (since the last event).
        let mut hist: Vec<History> = Vec::new();
        let mut seg = SegmentPoints::default();
        // What the step integrates: the flux or charge of a non-linear element, else the state.
        let integrated = |k: usize, x: f64| eng.curve_of_state(k).map_or(x, |c| c.value(x));
        let restart = |sol: &Sol, x: &[f64], hist: &mut Vec<History>, seg: &mut SegmentPoints| {
            hist.clear();
            hist.extend(state_elements.iter().zip(x).map(|(&j, &x)| History {
                x,
                x_prev: x,
                y: eng.y_of(sol, j),
            }));
            let d0 = |(k, &j): (usize, &usize)| match eng.curve_of_state(k) {
                Some(_) => eng.y_of(sol, j),
                None => eng.derivative(sol, j),
            };
            seg.start(
                x.iter().enumerate().map(|(k, &x)| integrated(k, x)),
                state_elements.iter().enumerate().map(d0),
            );
        };
        restart(&sol, &x, &mut hist, &mut seg);
        let mut scale: Vec<f64> = x.iter().map(|v| v.abs()).collect();
        // Transformer windings: (group, |n_k|) per state, for the error scale of coupled
        // currents (module docs, "Step control").
        let winding_ref: Vec<Option<(usize, f64)>> = state_elements
            .iter()
            .map(|&j| eng.mag.winding_of[j].map(|(g, w)| (g, eng.mag.groups[g].n[w].abs())))
            .collect();
        // Largest current referred to winding 1, max_l N_l·|i_l|/N_1, per transformer (A;
        // scratch, recomputed per step).
        let mut group_scale = vec![0.0_f64; eng.mag.groups.len()];

        // Factors of the recent step lengths and switch states, also the step-doubling half
        // steps (module docs, "Factor reuse").
        let mut system = known_steps.unwrap_or_else(|| StepSystem::new(&eng));
        // The step under way, its two half steps, and its error estimate per state (V or A); the
        // memory is used again for every step.
        let mut new = StepEnd::new(&eng);
        let (mut mid, mut half) = (new.clone(), new.clone());
        let mut mid_hist: Vec<History> = Vec::with_capacity(ns);
        let mut lte: Vec<f64> = Vec::new();
        // Step length in use (s), on the ladder h_max·2^(−k/2); steps cut at a breakpoint are
        // shorter.
        let mut h = opts.h_max;
        // Start of the current interval between breakpoints (s) and the local clock τ since
        // then (s): t = t_seg0 + τ, rounded once.
        let (mut t_seg0, mut tau) = (t, 0.0);
        // Located diode event: (time, refinements so far).
        let mut pending: Option<(f64, usize)> = None;
        // The pending event is a step of the minimum length at a crossing that lies at the
        // step start (see below): the state changes at its end, not counted as late.
        let mut min_step_event = false;
        // Located change of a comparator of the control loop: (time, refinements so far).
        let mut compared: Option<(f64, usize)> = None;
        // Consecutive state flips at the step start without a step (guard against a loop).
        let mut zero_flips = 0;
        // Diodes/IGBTs flipped at the step start since the last accepted step.
        let mut flipped_at_t: Vec<usize> = Vec::new();
        // Stiff off-state loops of the switch states `stiff_on` (recomputed when they change).
        let (mut stiff_on, mut stiff) = (on.clone(), eng.relaxation(&on));
        let mut on_mask = pack_switch_mask(&on);
        let no_curves = eng.curves.is_empty();
        let has_windings = !group_scale.is_empty();
        // Accepted SDIRK4 steps of length h_max still to take before the trapezoidal rule is
        // tried again at h_max (module docs, "Step control"; count).
        let mut tr_retry = 0usize;
        // No switch, IGBT or diode and only smooth sources: SDIRK4 may take the
        // error-controlled steps (module docs).
        let smooth = smooth_sources && no_curves && !self.elements.iter().any(|e| e.is_switched());
        while t < opts.t_stop {
            if res.steps_accepted + res.steps_rejected >= MAX_SWITCHING_STEPS {
                return Err(Error::InvalidParameter(format!(
                    "more than {MAX_SWITCHING_STEPS} steps: raise h_max or shorten the run"
                )));
            }
            if res.times.len() >= max_points {
                return Err(too_many_values(max_values));
            }
            let gate_bp = eng.next_gate_edge(t);
            let period_bp = next_multiple(t, opts.t_break);
            let update_bp = on_state
                .as_ref()
                .map_or(f64::INFINITY, |u| next_multiple(t, u.interval));
            // A jump of a source in a capacitor loop: the step to it ends on its left limit.
            // Next to another breakpoint it is taken there (`JUMP_SNAP_FRACTION`).
            let other_bp = gate_bp
                .min(opts.t_stop)
                .min(period_bp)
                .min(eng.next_sample());
            // An update next to another breakpoint is made there: the multiple of the interval and a
            // gate edge that are meant to coincide differ by rounding.
            let update_snap = on_state
                .as_ref()
                .map_or(0.0, |u| snap(other_bp).max(1e-9 * u.interval));
            let update_bp = if (update_bp - other_bp).abs() <= update_snap {
                other_bp
            } else {
                update_bp
            };
            let other_bp = other_bp.min(update_bp);
            let jump_at = eng.next_loop_source_jump(t.max(last_jump));
            let jump_bp = if (jump_at - other_bp).abs() <= snap(other_bp) {
                other_bp
            } else {
                jump_at
            };
            let mut bp = other_bp.min(jump_bp);
            if let Some((te, _)) = pending {
                bp = bp.min(te);
            }
            if let Some((te, _)) = compared {
                bp = bp.min(te);
            }
            let first = seg.n == 1;
            let h_step = h.min(opts.h_max);
            // A step has the length h exactly; its end time is counted on the local clock τ
            // since the last breakpoint, t = t_seg0 + τ (module docs, "Factor reuse"). Only a
            // step cut at a breakpoint takes the length to it, on the local clock.
            let tau1 = tau + h_step;
            let mut t1 = t_seg0 + tau1;
            let ht = if t1 >= bp - 0.01 * (t1 - t) {
                t1 = bp;
                Some((bp - t_seg0) - tau)
                    .filter(|&d| d > 0.0)
                    .unwrap_or(bp - t)
            } else {
                h_step
            };
            if t1 <= t {
                return Err(Error::StepTooSmall { t, h: ht });
            }
            // The step to a source jump ends on the left limit of the sources.
            let source_jump = t1 == jump_bp;
            // Distance of the left and right limit: beyond the jump also when it is snapped.
            let side = Engine::jump_side(t1, opts.h_max).max(if source_jump {
                2.0 * (jump_at - t1).abs()
            } else {
                0.0
            });
            eng.source_shift.set(if source_jump { -side } else { 0.0 });

            if stiff_on != on {
                stiff = eng.relaxation(&on);
                stiff_on.clone_from(&on);
                on_mask = pack_switch_mask(&on);
            }
            // Rule of this step (module docs, "Step control"): in a circuit without switches
            // and diodes the trapezoidal rule for a step of length h_max (dt_max sets the step),
            // SDIRK4 where the error control sets it; the trapezoidal rule throughout in a
            // switched circuit.
            let use_sdirk = smooth && ns > 0 && (h_step < opts.h_max || tr_retry > 0);
            let event_cut =
                pending.is_some_and(|(te, _)| t1 == te) || compared.is_some_and(|(te, _)| t1 == te);
            let rule = StepRule {
                on: &on,
                on_mask,
                stiff: &stiff.elements,
                has_stiff: stiff.has_elements,
                method: StepMethod::Trapezoidal,
                drive: Drive::All,
                cacheable: !event_cut,
                states_only: false,
            };
            let attempt = if use_sdirk {
                res.steps_sdirk += 1;
                eng.sdirk_step(
                    &mut system,
                    &mut new,
                    &mut half,
                    &mut lte,
                    t,
                    t1,
                    ht,
                    &hist,
                    &rule,
                )
            } else {
                let mut trapezoidal = || -> Result<()> {
                    eng.step(&mut system, &mut new, t1, ht, &hist, &rule)?;
                    if first && ns > 0 {
                        // First step after an event: no x‴ estimate from the segment yet; estimate
                        // the LTE by step doubling (two half steps, Richardson: LTE ≈
                        // 4/3·|x_h/2 − x_h| for a second-order method). Both half steps use the
                        // same length hh (one factorisation for the pair).
                        let hh = 0.5 * ht;
                        eng.step(&mut system, &mut mid, t + hh, hh, &hist, &rule)?;
                        mid_hist.clear();
                        mid_hist.extend(
                            mid.x
                                .iter()
                                .zip(&mid.y)
                                .zip(&hist)
                                .map(|((&x, &y), h0)| History { x, x_prev: h0.x, y }),
                        );
                        let half_rule = StepRule {
                            states_only: no_curves,
                            ..rule
                        };
                        eng.step(&mut system, &mut half, t1, hh, &mid_hist, &half_rule)?;
                        lte.resize(ns, 0.0);
                        for ((l, &xh), &x1) in lte.iter_mut().zip(&half.x).zip(&new.x) {
                            *l = (xh - x1).abs() * (4.0 / 3.0);
                        }
                    } else if ns > 0 {
                        // LTE = h³/12·|x‴|, x‴ ≈ 6·f[t₀,…,t₃].
                        let (w, h3) = (seg.weights(ht), ht.powi(3) / 12.0);
                        lte.resize(ns, 0.0);
                        if no_curves {
                            let scale_dd = 6.0 * h3;
                            let (s1, s2) = (&seg.x[1][..ns], &seg.x[2][..ns]);
                            let (w1, w2) = (w[1], w[2]);
                            if seg.n >= 3 {
                                let s0 = &seg.x[0][..ns];
                                let w0 = w[0];
                                for k in 0..ns {
                                    let x1k = s1[k];
                                    let x2k = s2[k];
                                    let dd = w0 * (x1k - s0[k])
                                        + w1 * (x2k - x1k)
                                        + w2 * (new.x[k] - x2k);
                                    lte[k] = scale_dd * dd.abs();
                                }
                            } else {
                                let d0 = &seg.d0[..ns];
                                let w3 = w[3];
                                for k in 0..ns {
                                    let x1k = s1[k];
                                    let x2k = s2[k];
                                    let dd = w3 * d0[k] + w1 * (x2k - x1k) + w2 * (new.x[k] - x2k);
                                    lte[k] = scale_dd * dd.abs();
                                }
                            }
                        } else {
                            for (k, &x1) in new.x.iter().enumerate() {
                                let val = h3 * (6.0 * seg.dd3(k, integrated(k, x1), &w)).abs();
                                lte[k] =
                                    val / eng.curve_of_state(k).map_or(1.0, |c| c.incremental(x1));
                            }
                        }
                    } else {
                        lte.clear();
                    }
                    Ok(())
                };
                trapezoidal()
            };
            match attempt {
                // The segments of the non-linear elements at the step end were not found: they
                // are for a short enough step, whose end lies next to its start.
                Err(Error::NoConvergence { .. }) if !no_curves => {
                    res.steps_rejected += 1;
                    h = 0.25 * ht;
                    if h < opts.h_min {
                        return Err(Error::StepTooSmall { t, h });
                    }
                    continue;
                }
                other => other?,
            }
            let x1 = &new.x;

            // Error ratio against the limit abs_tol + rel_tol·max|x|; a winding current is
            // scaled with the largest current of its transformer, referred to its turns.
            let mut r: f64 = 0.0;
            if no_curves && !stiff.has_elements && !has_windings {
                let (abs_tol, rel_tol) = (opts.abs_tol, opts.rel_tol);
                for k in 0..ns {
                    let sc = scale[k].max(x1[k].abs());
                    r = r.max(lte[k] / (abs_tol + rel_tol * sc));
                }
            } else {
                if has_windings {
                    group_scale.fill(0.0);
                    for (k, w) in winding_ref.iter().enumerate() {
                        if let Some((g, n)) = *w {
                            group_scale[g] = group_scale[g].max(n * scale[k].max(x1[k].abs()));
                        }
                    }
                }
                for k in 0..ns {
                    if stiff.has_elements && stiff.elements[state_elements[k]] {
                        // Quasi-static (backward Euler, module docs): no error control.
                        continue;
                    }
                    let mut sc = scale[k].max(x1[k].abs());
                    if has_windings {
                        if let Some((g, n)) = winding_ref[k] {
                            sc = sc.max(group_scale[g] / n);
                        }
                    }
                    r = r.max(lte[k] / (opts.abs_tol + opts.rel_tol * sc));
                    if !no_curves {
                        if let Some(c) = eng.curve_of_state(k) {
                            // Distance of the characteristic from the straight line between the two points
                            // of the waveform at the mean flux or charge; ∝ h² (module docs).
                            let mean = 0.5 * (c.value(hist[k].x) + c.value(x1[k]));
                            let bend = (c.inverse(mean) - 0.5 * (hist[k].x + x1[k])).abs();
                            let limit = opts.abs_tol + BEND_TOL_RATIO * opts.rel_tol * sc;
                            r = r.max((bend / limit).powf(1.5));
                        }
                    }
                }
            }
            // The estimate of the trapezoidal rule is ∝ h³, that of SDIRK4 the error of the embedded
            // third-order solution, ∝ h⁴.
            let order = if use_sdirk { 4.0 } else { 3.0 };
            let fac = || {
                // Below this ratio the factor has its limit 2 with either order.
                if r > 0.04 {
                    (0.9 * r.powf(-1.0 / order)).clamp(0.2, 2.0)
                } else {
                    2.0
                }
            };
            if r > 1.0 {
                res.steps_rejected += 1;
                if !use_sdirk {
                    // The trapezoidal rule does not reach the tolerance at this length:
                    // SDIRK4 for the next steps, also at h_max.
                    tr_retry = TRAPEZOIDAL_RETRY_STEPS;
                }
                let h_new = ht * fac();
                if h_new < opts.h_min {
                    return Err(Error::StepTooSmall { t, h: h_new });
                }
                // The next lower step of the ladder (h_new itself if that is below h_min).
                h = Some(ladder_floor(h_new, opts.h_max))
                    .filter(|&l| l >= opts.h_min)
                    .unwrap_or(h_new);
                continue;
            }

            // Capacitor loops (module docs): the current of a loop capacitor is not a function
            // of the states, and the companion model of the step only gives it to first order
            // (SDIRK stage) or with the alternation of the trapezoidal rule. The consistent
            // solution at the step end has it from the derivative of the loop law. The same holds for
            // the voltages of the inductors of a cut set.
            let loops = stiff.has_elements;
            if !stiff.cuts.is_empty() {
                // The same for a cut set through off-state elements; the current of one of its elements
                // follows from the law.
                new.sol = eng.consistent(t1, &new.x, &on, Some(&stiff))?;
                let lasting = eng.laws.get().map_or(&[][..], |l| &l.elements);
                for (j, k) in eng.state_of.iter().enumerate() {
                    let Some(k) = *k else {
                        continue;
                    };
                    let bound = stiff.elements[j] || stiff.in_cuts.contains(&j);
                    if bound {
                        new.x[k] = new.sol.i()[j];
                    }
                    if bound || lasting.contains(&j) {
                        new.y[k] = eng.y_of(&new.sol, j);
                    }
                }
            } else if let Some(laws) = eng.laws.get().filter(|_| !loops) {
                new.sol = eng.consistent(t1, &new.x, &on, None)?;
                for &j in &laws.elements {
                    if let Some(k) = eng.state_of[j] {
                        new.y[k] = eng.y_of(&new.sol, j);
                    }
                }
            }

            // A comparator of the control loop changes inside the step: retake the step up to half of the
            // resolution behind the crossing, so that the signal is on the far side of the threshold.
            // A crossing within the resolution of the step end is taken there.
            if let Some((dt, resolution)) = eng.comparator_crossing(t, ht, &sol, &new.sol) {
                let tries = compared.map_or(0, |(_, n)| n);
                let te = t + (dt + 0.5 * resolution).max(resolution);
                if ht - dt > 1.5 * resolution && te < t1 && tries < MAX_COMPARATOR_REFINEMENTS {
                    res.steps_rejected += 1;
                    compared = Some((te, tries + 1));
                    continue;
                }
            }

            // Diode sign change inside the step: retake the step up to the crossing.
            let refinements = pending.map_or(0, |(_, n)| n);
            let at_pending = pending.is_some_and(|(te, _)| te == t1);
            let at_min_step = min_step_event && at_pending;
            let mut flips: Vec<usize> = Vec::new();
            // A crossing within the resolution of the step start, changed at the end of this
            // step (not a late event).
            let mut resolved_in_step = false;
            if let Some((frac, j)) = eng.crossing(t, &sol, &new.sol, &on) {
                // A crossing closer to the step start than 1e-9 of the step or than h_min (or
                // than the resolution of t: t + frac·h rounds to t) is at the step start; a
                // step to it would be shorter than h_min (refinement steps shrink, so a
                // bound relative to the step alone admits steps of a few ulp of t, whose
                // companion conductances 2C/h and resistances 2L/h make the system singular).
                // Nor can a step resolve a current sign change closer than the round-off
                // limit of the current (`Engine::current_resolution`).
                let h_res = (1e-9 * ht)
                    .max(opts.h_min)
                    .max(eng.current_resolution(t, &sol, &new.sol, ht, &on, j));
                let at_start = frac * ht <= h_res || t + frac * ht <= t;
                // Length of the step that takes such a crossing (at least the resolution of t).
                let dt_min = h_res.max(4.0 * f64::EPSILON * t.abs());
                // Shortest retake after a state change at the step start that did not hold:
                // short enough for the event to be at most that late, long enough for a
                // well-conditioned step.
                let h_retry = (1e-3 * ht).max(1e3 * opts.h_min).min(ht);
                if at_start && !at_min_step && flipped_at_t.contains(&j) {
                    // `j` already changed state at `t` (or could not): flipping again would
                    // loop. Change the state at the end of a short step instead.
                    if !at_pending && ht > 2.0 * h_retry {
                        res.steps_rejected += 1;
                        pending = Some((t + h_retry, MAX_EVENT_REFINEMENTS));
                        continue;
                    }
                    flips.push(j);
                    if refinements < MAX_EVENT_REFINEMENTS {
                        res.late_events += 1;
                    }
                } else if frac == 0.0 && !at_min_step {
                    // Indicator already violated at the step start: flip now, without a step.
                    res.steps_rejected += 1;
                    zero_flips += 1;
                    if zero_flips > 4 * ne + 4 {
                        return Err(Error::NoConvergence {
                            iterations: zero_flips,
                        });
                    }
                    pending = None;
                    flipped_at_t.push(j);
                    let before = sol.clone();
                    let before_on = on.clone();
                    // With the elements as close to their sign change (see `Engine::marginal`).
                    let mut group = vec![j];
                    group.extend(eng.marginal(t, &new.sol, &on, &[j]));
                    // They were as close at the end of the step. A thyristor that still conducts at its
                    // start stays on: turned off too early, it cannot turn on again without a gate pulse.
                    let conducts = |k: usize| {
                        let g = eng.indicator(t, &sol, k, true);
                        g.is_some_and(|g| g > 2.0 * eng.abs_tol)
                    };
                    group.retain(|&k| {
                        k == j || !on[k] || !eng.thyristors.contains(&k) || !conducts(k)
                    });
                    for &k in &group {
                        on[k] = !on[k];
                    }
                    let x_new;
                    (sol, x_new) = eng.settle(t, &x, &mut on, false)?;
                    if on != before_on {
                        x = x_new;
                        push_events(&mut res, &eng, t, &before, &before_on, &sol, &on, opts);
                        record(&mut res, t, &sol, &on);
                        restart(&sol, &x, &mut hist, &mut seg);
                        continue;
                    }
                    // The consistent solution at `t` keeps the state (the indicator is still
                    // within `abs_tol` of its threshold there, the crossing is a fraction of
                    // h_min later): take a short step and change the state at its end.
                    sol = before;
                    pending = Some((t + h_retry, MAX_EVENT_REFINEMENTS));
                    continue;
                } else if at_start && !at_min_step && ht > dt_min {
                    // Crossing at the step start with the indicator still positive there (a
                    // diode current of a few abs_tol that reverses steeply). Flipped at the
                    // start, the current would be forced through r_off and settle would turn
                    // the diode on again (a loop); a step to the crossing would be shorter
                    // than the solver resolves. Take one step of the minimum length and
                    // change the state at its end.
                    res.steps_rejected += 1;
                    pending = Some((t + dt_min, MAX_EVENT_REFINEMENTS));
                    min_step_event = true;
                    continue;
                } else if at_start && !at_min_step {
                    // The same with a step (cut by the error control) no longer than that
                    // minimum length: change the state at the end of this step.
                    flips.push(j);
                    resolved_in_step = true;
                } else if (1.0 - frac) * ht <= (1e-9 * ht).max(opts.h_min) {
                    // Crossing within 1e-9 of the step or h_min before the step end: the
                    // located instant is reached, change the state at the end of this step. A
                    // retake would be shorter by less than h_min; near a crossing of two
                    // diodes at once, whose indicators differ by round-off, the retakes would
                    // alternate between them until the refinements run out (a late event).
                    flips.push(j);
                    resolved_in_step = true;
                } else if refinements < MAX_EVENT_REFINEMENTS {
                    res.steps_rejected += 1;
                    pending = Some((t + frac * ht, refinements + 1));
                    continue;
                } else {
                    flips.push(j);
                }
            } else if at_pending {
                // Reached the located instant without a sign change: the indicator is within
                // the interpolation error of 0, change the state here.
                let d = eng.diode_nearest_zero(t, &new.sol, &on);
                flips.extend(d);
            }
            if !flips.is_empty()
                && refinements >= MAX_EVENT_REFINEMENTS
                && !at_min_step
                && !resolved_in_step
            {
                res.late_events += 1;
            }
            if !flips.is_empty() {
                // Every other diode that is as close to its sign change changes state at the
                // same event: two blocking diodes in series share the voltage and cross zero
                // together up to rounding. Turning on only the first one leaves the second
                // at zero voltage, so the first carries no current and turns off again.
                let extra = eng.marginal(t, &new.sol, &on, &flips);
                flips.extend(extra);
            }
            min_step_event = false;
            pending = None;
            compared = None;

            // Accept.
            res.steps_accepted += 1;
            if use_sdirk && h_step >= opts.h_max {
                tr_retry = tr_retry.saturating_sub(1);
            }
            if no_curves {
                seg.push_slice(ht, &new.x);
            } else {
                seg.push(ht, new.x.iter().enumerate().map(|(k, &x)| integrated(k, x)));
            }
            for (k, (&x, &y)) in new.x.iter().zip(&new.y).enumerate() {
                scale[k] = scale[k].max(x.abs());
                hist[k] = History {
                    x,
                    x_prev: hist[k].x,
                    y,
                };
            }
            // Hysteresis on the ladder: an accepted step never shrinks h (also a step cut at
            // a breakpoint keeps it); h grows to the largest ladder step within the proposed
            // ht·fac (by √2 for fac ≥ √2, i.e. r ≤ 0.258; by 2 for fac = 2).
            if h < opts.h_max {
                h = h.max(ladder_floor(ht * fac(), opts.h_max));
            }
            zero_flips = 0;
            flipped_at_t.clear();
            if t1 == bp {
                (t_seg0, tau) = (t1, 0.0);
            } else {
                tau = tau1;
            }
            t = t1;
            std::mem::swap(&mut x, &mut new.x);
            std::mem::swap(&mut sol, &mut new.sol);
            record(&mut res, t, &sol, &on);
            let progress = Progress {
                t,
                t_simulated: t - opts.t_start,
                period: 0,
                shooting_iteration: 0,
                steps_accepted: res.steps_accepted,
            };
            if observer(progress) == Control::Stop {
                return Err(Error::Cancelled);
            }
            if t >= opts.t_stop {
                break;
            }

            if source_jump {
                // Right limit of the sources from here on; the charges of the capacitor
                // loops redistribute at the jump.
                eng.source_shift.set(side);
                // Every jump up to the right limit (another source's too) is taken with it.
                last_jump = t + side;
                x = eng.redistribute(t, &x, &on, opts.h_max)?;
            }
            // New on-state parameters hold from here on: the voltages jump, the states do not.
            // The control loop reads the junction temperatures after it.
            let mut new_on_state = false;
            if let Some(u) = on_state.as_mut().filter(|_| t == update_bp) {
                new_on_state = eng.set_on_state(&(u.update)(&res)?);
                if new_on_state {
                    system.lu = StepFactors::default();
                    system.scratch.clear();
                }
            }
            // A gate edge within the resolution of the gate times after a source jump is not
            // a breakpoint of its own (`Pwm::next_edge`): it is taken with the jump.
            // The control loop reads the solution right before `t`; a gate that starts a new
            // period takes over its duty.
            let new_duty = eng.control(t, false, &sol, &mut controller)?;
            // The same holds for a step that ends within that resolution before an edge for
            // another reason, as at a sampling instant of the control loop or at an update of the
            // on-state parameters.
            let near_edge = source_jump || controller.is_some() || t == update_bp;
            let gate_event = t == gate_bp || new_duty || (near_edge && eng.gates_differ(t, &on));
            // A multiple of t_break starts a new period: integrate on exactly as a run that
            // starts there (switch states set and settled from all-off, step h_max, error
            // scale |x|), so that each period of a periodic run is the same function of the
            // state at its start, whatever the step history before it (module docs).
            let period_start = t == period_bp;
            if gate_event || period_start || source_jump || new_on_state || !flips.is_empty() {
                let before = sol.clone();
                let before_on = on.clone();
                let reset = gate_event || period_start;
                if reset {
                    eng.set_gates(t, &mut on);
                }
                for j in flips {
                    on[j] = !on[j];
                }
                let x_new;
                (sol, x_new) = eng.settle(t, &x, &mut on, reset)?;
                if on != before_on {
                    x = x_new;
                    push_events(&mut res, &eng, t, &before, &before_on, &sol, &on, opts);
                    record(&mut res, t, &sol, &on);
                    restart(&sol, &x, &mut hist, &mut seg);
                } else if source_jump || new_on_state {
                    // Same switch states, new capacitor voltages or on-state voltages: the right
                    // limit is a second point at this time, and integration restarts from it.
                    x = x_new;
                    record(&mut res, t, &sol, &on);
                    restart(&sol, &x, &mut hist, &mut seg);
                } else if period_start {
                    // Same states: nothing to record, but restart from the settled solution
                    // (and the relaxed stiff-loop currents) like the start of a run.
                    x = x_new;
                    restart(&sol, &x, &mut hist, &mut seg);
                } else {
                    sol = before;
                }
                if period_start {
                    h = opts.h_max;
                    tr_retry = 0;
                    for (s, v) in scale.iter_mut().zip(&x) {
                        *s = v.abs();
                    }
                }
            }
            // The signals of comparators can jump with the switches (the voltage of a switched node), and
            // the thresholds with the controller: act on that at the same instant.
            let mut rounds = 0;
            while controller.is_some() && eng.comparator_due(t, &sol) {
                rounds += 1;
                if rounds > MAX_EVENTS_AT_ONCE {
                    return Err(Error::InvalidParameter(format!(
                        "control loop: the comparators switch without end at t = {t} s: give them a \
                         delay (t_comparator) or a hysteresis"
                    )));
                }
                if !eng.control(t, false, &sol, &mut controller)? && !eng.gates_differ(t, &on) {
                    continue;
                }
                let (before, before_on) = (sol.clone(), on.clone());
                eng.set_gates(t, &mut on);
                let (after, x_new) = eng.settle(t, &x, &mut on, true)?;
                if on != before_on {
                    (sol, x) = (after, x_new);
                    push_events(&mut res, &eng, t, &before, &before_on, &sol, &on, opts);
                    record(&mut res, t, &sol, &on);
                    restart(&sol, &x, &mut hist, &mut seg);
                }
            }
        }
        res.final_state = x;
        res.factorizations = eng.factorizations.get();
        res.linear_solves = eng.solves.get();
        res.nnz_lu = eng.nnz_lu.get();
        if let Some(cache) = cache {
            eng.fill_cache(cache);
            cache.step = Some(system);
        }
        let trace = eng.control.into_inner().map(|c| c.trace);
        Ok(Run {
            waveforms: res,
            trace: trace.unwrap_or_default(),
            end: RunEnd { sol, on },
        })
    }
}

impl Engine<'_> {
    /// One step to `t1` (s) of length `ht` (s) from the histories `hist` by `rule`: `end` gets the
    /// solution and the new states x and y = k·dx/dt. The LU factors are cached in `system` per (step,
    /// rule, switch states). With [`Drive::None`] it is the homogeneous step of the error filter in
    /// [`Self::sdirk_step`].
    fn step(
        &self,
        system: &mut StepSystem,
        end: &mut StepEnd,
        t1: f64,
        ht: f64,
        hist: &[History],
        rule: &StepRule,
    ) -> Result<()> {
        if self.curves.is_empty() {
            return self.step_on(system, end, t1, ht, hist, rule, &[]);
        }
        // Segments of the characteristics that contain the end of the step (module docs,
        // "Non-linear inductors and capacitors").
        let start = || -> (Vec<usize>, Vec<f64>) {
            let x: Vec<f64> = self.curves.iter().map(|c| hist[c.state].x).collect();
            let s = self.curves.iter().zip(&x);
            (s.map(|(c, &x)| c.curve.segment_at(x)).collect(), x)
        };
        let (mut segments, mut at) = start();
        let limit = 64
            + 4 * self
                .curves
                .iter()
                .map(|c| c.curve.segments())
                .sum::<usize>();
        for round in 0..limit {
            self.step_on(system, end, t1, ht, hist, rule, &segments)?;
            // The first characteristic that leaves its segment on the way from `at` to the end:
            // (fraction of the way, index, boundary, next segment).
            let mut leaves: Option<(f64, usize, f64, usize)> = None;
            for (q, (c, &s)) in self.curves.iter().zip(&segments).enumerate() {
                let (lo, hi) = c.curve.range(s);
                let x = end.x[c.state];
                if !x.is_finite() {
                    return Err(Error::NonFinite("state of a non-linear element".into()));
                }
                let (edge, next) = if x > hi {
                    (hi, s + 1)
                } else if x < lo {
                    (lo, s.wrapping_sub(1))
                } else {
                    continue;
                };
                // On the boundary up to rounding: either segment has this point.
                if (x - edge).abs() <= 1e-12 * edge.abs().max(x.abs()) {
                    continue;
                }
                let way = x - at[q];
                let f = if way == 0.0 {
                    0.0
                } else {
                    ((edge - at[q]) / way).clamp(0.0, 1.0)
                };
                if leaves.is_none_or(|l| f < l.0) {
                    leaves = Some((f, q, edge, next));
                }
            }
            let Some((f, q, edge, next)) = leaves else {
                return Ok(());
            };
            if round < SEGMENT_JUMPS {
                for (s, c) in segments.iter_mut().zip(&self.curves) {
                    *s = c.curve.segment_at(end.x[c.state]);
                }
                if round + 1 == SEGMENT_JUMPS {
                    (segments, at) = start();
                }
                continue;
            }
            for (a, c) in at.iter_mut().zip(&self.curves) {
                *a += f * (end.x[c.state] - *a);
            }
            at[q] = edge;
            segments[q] = next;
        }
        Err(Error::NoConvergence { iterations: limit })
    }

    /// [`Self::step`] with the non-linear elements on the lines of the given `segments` of their
    /// characteristics (one per entry of [`Engine::curves`]), also beyond the ends of the segments.
    #[allow(clippy::too_many_arguments)]
    fn step_on(
        &self,
        system: &mut StepSystem,
        end: &mut StepEnd,
        t1: f64,
        ht: f64,
        hist: &[History],
        rule: &StepRule,
        segments: &[usize],
    ) -> Result<()> {
        let StepSystem {
            sys,
            lu,
            scratch,
            inputs,
            map_buf,
            work,
            x: xs,
            ..
        } = system;
        // Time at which the sources are evaluated (the side of a source jump at `t1`).
        let ts = t1 + self.source_shift.get();
        let (on, on_mask, method) = (rule.on, rule.on_mask, rule.method);
        let bits = ht.to_bits();
        let known = lu.lookup(|(b, m, o, s)| {
            *b == bits && *m == method && o.matches(on, on_mask) && s.as_slice() == segments
        });
        let states_only = rule.states_only && self.curves.is_empty();
        if !known && !rule.cacheable {
            // One-off event refinement step: keep it out of FactorCache so hot ladder entries and
            // their LinearMaps are never evicted, and refactor in place from the matching scratch
            // slot whenever the switch state recurs.
            let slot_idx = scratch.iter().position(|s| {
                s.method == method && s.on.matches(on, on_mask) && s.segments == segments
            });
            let slot = match slot_idx {
                Some(idx) => {
                    let s = &mut scratch[idx];
                    if s.bits != bits {
                        // Invalidate before in-place refactor so an error never leaves a stale
                        // step length paired with partially overwritten factors.
                        s.bits = f64::NAN.to_bits();
                        self.stamp_step_matrix(sys, ht, rule, segments);
                        self.refactor_lu(&mut s.lu, &mut sys.a)?;
                        self.nnz_lu.set(self.nnz_lu.get().max(s.lu.nnz()));
                        s.bits = bits;
                    }
                    s
                }
                None => {
                    self.stamp_step_matrix(sys, ht, rule, segments);
                    let factors = self.factor(&mut sys.a)?;
                    self.nnz_lu.set(self.nnz_lu.get().max(factors.nnz()));
                    make_scratch_room(scratch, factors.nnz());
                    scratch.push(ScratchSlot {
                        method,
                        on: SwitchKey::from_slice(on, on_mask),
                        segments: segments.to_vec(),
                        bits,
                        lu: factors,
                    });
                    scratch.last_mut().expect("just pushed")
                }
            };
            self.stamp_step_rhs(sys, ts, ht, hist, rule, segments);
            slot.lu.solve_into(&sys.b, work, xs)?;
            self.count_solve();
            if states_only {
                let n_nodes = self.n_nodes;
                for (x_out, e) in end.x.iter_mut().zip(&self.states) {
                    *x_out = e.x_from_unknowns(xs, n_nodes);
                }
            } else {
                self.read_step(xs, ts, ht, hist, rule, segments, &mut end.sol);
                for (k, e) in self.states.iter().enumerate() {
                    (end.x[k], end.y[k]) = e.x_y(&end.sol);
                }
            }
            return Ok(());
        }
        if !known {
            self.stamp_step_matrix(sys, ht, rule, segments);
            let factors = self.factor(&mut sys.a)?;
            self.nnz_lu.set(self.nnz_lu.get().max(factors.nnz()));
            lu.insert(
                (
                    bits,
                    method,
                    SwitchKey::from_slice(on, on_mask),
                    segments.to_vec(),
                ),
                factors,
            );
        }
        let entry = lu.current().expect("factorised");
        // Values of the states in the inputs of a map: backward Euler has no history y.
        let ns = hist.len();
        let states = match method {
            StepMethod::Trapezoidal => 2 * ns,
            _ => ns,
        };
        if let Some(map) = &entry.map {
            inputs.clear();
            inputs.extend(hist.iter().map(|h| h.x));
            if states > ns {
                inputs.extend(hist.iter().map(|h| h.y));
            }
            self.push_drive(inputs, ts, rule.drive);
            self.apply_map_into(map, inputs, map_buf, &mut end.sol)?;
        } else {
            self.stamp_step_rhs(sys, ts, ht, hist, rule, segments);
            entry.lu.solve_into(&sys.b, work, xs)?;
            self.count_solve();
            entry.uses += 1;
            if states_only {
                let n_nodes = self.n_nodes;
                for (x_out, e) in end.x.iter_mut().zip(&self.states) {
                    *x_out = e.x_from_unknowns(xs, n_nodes);
                }
            } else {
                self.read_step(xs, ts, ht, hist, rule, segments, &mut end.sol);
            }
            if self.curves.is_empty() && self.wants_step_map(states, entry.uses) {
                let mut unit = vec![History::default(); ns];
                let mut column = Sol::new(self.n_nodes, self.c.elements.len());
                let rows = column.values.len();
                let active = self.active_rows.clone();
                let map = LinearMap::build_rows(
                    active.clone(),
                    rows,
                    self.map_inputs(states),
                    |k, out| {
                        unit.fill(History::default());
                        if k < ns {
                            unit[k].x = 1.0;
                        } else if k < states {
                            unit[k - ns].y = 1.0;
                        }
                        let drive = self.drive_of_input(k, states);
                        let rule = StepRule {
                            drive,
                            states_only: false,
                            ..*rule
                        };
                        self.stamp_step_rhs(sys, ts, ht, &unit, &rule, segments);
                        entry.lu.solve_into(&sys.b, work, xs)?;
                        self.count_solve();
                        self.read_step(xs, ts, ht, &unit, &rule, segments, &mut column);
                        if let Some(ref subset) = active {
                            for (dst, &r) in out.iter_mut().zip(subset) {
                                *dst = column.values[r];
                            }
                        } else {
                            out.copy_from_slice(&column.values);
                        }
                        Ok(())
                    },
                )?;
                lu.set_map(map);
            }
            if states_only {
                return Ok(());
            }
        }
        for (k, e) in self.states.iter().enumerate() {
            (end.x[k], end.y[k]) = e.x_y(&end.sol);
        }
        Ok(())
    }

    /// The matrix of a step of length `ht` (s).
    fn stamp_step_matrix(&self, sys: &mut MnaSystem, ht: f64, rule: &StepRule, segments: &[usize]) {
        let method_of = |j: usize| rule.method_of(j);
        sys.a.clear_values();
        let on_state = self.on_state.borrow();
        for (j, e) in self.c.elements.iter().enumerate() {
            e.stamp_transient(sys, self.map[j], ht, method_of(j));
            if let Some(br) = self.map[j].filter(|_| e.is_switched()) {
                e.stamp_switched(sys, br, rule.on[j], on_state[j]);
            }
        }
        for (c, &s) in self.curves.iter().zip(segments) {
            let j = c.element;
            let a = alpha(method_of(j), c.curve.slope(s), ht);
            self.c.elements[j].stamp_companion(sys, self.map[j], a);
        }
        self.mag.stamp_matrix_rows(sys, &self.map, ht, method_of);
    }

    /// β of a non-linear element in its segment `s`: that of a linear one whose history has the flux
    /// or charge of the step start on the line of the segment.
    fn beta_on(&self, c: &Curve, s: usize, ht: f64, hist: &[History], rule: &StepRule) -> f64 {
        let h = &hist[c.state];
        let on_line = History {
            x: c.curve.history_on(s, h.x),
            ..*h
        };
        beta(rule.method_of(c.element), c.curve.slope(s), ht, &on_line)
    }

    /// The right-hand side of a step of length `ht` (s) with the sources at `ts` (s).
    fn stamp_step_rhs(
        &self,
        sys: &mut MnaSystem,
        ts: f64,
        ht: f64,
        hist: &[History],
        rule: &StepRule,
        segments: &[usize],
    ) {
        sys.b.fill(0.0);
        let inv_h = 1.0 / ht;
        let two_inv_h = 2.0 * inv_h;
        if !rule.has_stiff {
            match rule.method {
                StepMethod::BackwardEuler => {
                    for &(_, state, a, b, c) in &self.rhs_caps {
                        sys.current(b, a, (c * inv_h) * hist[state].x);
                    }
                    for &(_, state, br, l) in &self.rhs_inds {
                        sys.branch_rhs(br, -((l * inv_h) * hist[state].x));
                    }
                }
                StepMethod::Trapezoidal => {
                    for &(_, state, a, b, c) in &self.rhs_caps {
                        let h = &hist[state];
                        sys.current(b, a, (c * two_inv_h) * h.x + h.y);
                    }
                    for &(_, state, br, l) in &self.rhs_inds {
                        let h = &hist[state];
                        sys.branch_rhs(br, -((l * two_inv_h) * h.x + h.y));
                    }
                }
                StepMethod::Bdf2 => {
                    let half_inv_h = 0.5 * inv_h;
                    for &(_, state, a, b, c) in &self.rhs_caps {
                        let h = &hist[state];
                        sys.current(b, a, (c * half_inv_h) * (4.0 * h.x - h.x_prev));
                    }
                    for &(_, state, br, l) in &self.rhs_inds {
                        let h = &hist[state];
                        sys.branch_rhs(br, -((l * half_inv_h) * (4.0 * h.x - h.x_prev)));
                    }
                }
            }
        } else {
            for &(j, state, a, b, c) in &self.rhs_caps {
                let h = &hist[state];
                let bv = match rule.method_of(j) {
                    StepMethod::BackwardEuler => (c * inv_h) * h.x,
                    StepMethod::Trapezoidal => (c * two_inv_h) * h.x + h.y,
                    StepMethod::Bdf2 => (0.5 * c * inv_h) * (4.0 * h.x - h.x_prev),
                };
                sys.current(b, a, bv);
            }
            for &(j, state, br, l) in &self.rhs_inds {
                let h = &hist[state];
                let bv = match rule.method_of(j) {
                    StepMethod::BackwardEuler => (l * inv_h) * h.x,
                    StepMethod::Trapezoidal => (l * two_inv_h) * h.x + h.y,
                    StepMethod::Bdf2 => (0.5 * l * inv_h) * (4.0 * h.x - h.x_prev),
                };
                sys.branch_rhs(br, -bv);
            }
        }
        for &(j, br, a, b) in &self.rhs_sources {
            sys.source_rhs(br, a, b, self.drive(j, ts, rule.drive));
        }
        if rule.drive.has_drops() {
            for &(j, br) in &self.rhs_drops {
                if rule.on[j] {
                    sys.branch_rhs(br, self.forward_drop(j).unwrap_or(0.0));
                }
            }
        }
        for (c, &s) in self.curves.iter().zip(segments) {
            let j = c.element;
            let b = self.beta_on(c, s, ht, hist, rule);
            self.c.elements[j].stamp_companion_rhs(sys, self.map[j], b);
        }
        if !self.mag.groups.is_empty() {
            let none = History::default();
            let hist_of = |j: usize| self.state_of[j].map_or(&none, |k| &hist[k]);
            self.mag
                .stamp_rhs_rows(sys, &self.map, ht, |j| rule.method_of(j), hist_of);
        }
    }

    /// The solution of a step from its unknowns `xs`; arguments as [`Self::stamp_step_rhs`].
    #[allow(clippy::too_many_arguments)]
    fn read_step(
        &self,
        xs: &[f64],
        ts: f64,
        ht: f64,
        hist: &[History],
        rule: &StepRule,
        segments: &[usize],
        sol: &mut Sol,
    ) {
        let n_nodes = self.n_nodes;
        sol.values[..n_nodes].copy_from_slice(&xs[..n_nodes]);
        let inv_h = 1.0 / ht;
        let two_inv_h = 2.0 * inv_h;
        for &elem in &self.read_elems {
            match elem {
                ReadElem::Branch { element, branch } => {
                    sol.values[n_nodes + element] = xs[n_nodes + branch];
                }
                ReadElem::Resistor {
                    element,
                    a,
                    b,
                    inv_r,
                } => {
                    sol.values[n_nodes + element] = (sol.volt(a) - sol.volt(b)) * inv_r;
                }
                ReadElem::CurrentSource { element } => {
                    sol.values[n_nodes + element] = self.drive(element, ts, rule.drive);
                }
                ReadElem::Vccs {
                    element,
                    gm,
                    c0,
                    c1,
                } => {
                    sol.values[n_nodes + element] = gm * (sol.volt(c0) - sol.volt(c1));
                }
                ReadElem::Capacitor {
                    element,
                    state,
                    a,
                    b,
                    c,
                } => {
                    let v = sol.volt(a) - sol.volt(b);
                    let h = &hist[state];
                    sol.values[n_nodes + element] = match rule.method_of(element) {
                        StepMethod::BackwardEuler => (c * inv_h) * (v - h.x),
                        StepMethod::Trapezoidal => (c * two_inv_h) * (v - h.x) - h.y,
                        StepMethod::Bdf2 => {
                            (1.5 * c * inv_h) * v - (0.5 * c * inv_h) * (4.0 * h.x - h.x_prev)
                        }
                    };
                }
                ReadElem::NonlinearCapacitor {
                    element,
                    curve_idx,
                    a,
                    b,
                } => {
                    let (c, s) = (&self.curves[curve_idx], segments[curve_idx]);
                    let v = sol.volt(a) - sol.volt(b);
                    let a_val = alpha(rule.method_of(element), c.curve.slope(s), ht);
                    sol.values[n_nodes + element] = a_val * v - self.beta_on(c, s, ht, hist, rule);
                }
            }
        }
    }

    /// One SDIRK4 step (module docs, "Step control") from `t0` to `t1` = t0 + `ht` (s) from the
    /// histories `hist` with the switch states of `rule`: five backward-Euler stages of length γ·`ht`
    /// that share one LU factorisation. Stage i solves X_i = x̂_i + γh·X′_i with
    /// x̂_i = x_n + h·Σ_(j<i) a_ij·X′_j at t0 + c_i·h, i.e. a backward-Euler companion of step γh
    /// from the history x̂_i; h·X′_j = (X_j − x̂_j)/γ. The method is stiffly accurate, so the
    /// solution at `t1` is the last stage (circuit equations satisfied at `t1`, y = k·X′_5 the
    /// consistent derivative). Writes the solution, x and y to `end` and the error estimate per state
    /// (V or A) to `err`: the difference x_(n+1) − x̂_(n+1) to the embedded third-order solution
    /// x̂_(n+1) = x_n + h·Σ b̂_j·X′_j, filtered by (I − γhJ)⁻¹ (one more solve into `scratch`, below).
    #[allow(clippy::too_many_arguments)]
    fn sdirk_step(
        &self,
        system: &mut StepSystem,
        end: &mut StepEnd,
        scratch: &mut StepEnd,
        err: &mut Vec<f64>,
        t0: f64,
        t1: f64,
        ht: f64,
        hist: &[History],
        rule: &StepRule,
    ) -> Result<()> {
        let ns = hist.len();
        let hg = SDIRK_GAMMA * ht;
        let inv_gamma = 1.0 / SDIRK_GAMMA;
        let states_only = self.curves.is_empty();
        let stage_fast = StepRule {
            method: StepMethod::BackwardEuler,
            states_only,
            ..*rule
        };
        let stage_final = StepRule {
            method: StepMethod::BackwardEuler,
            states_only: false,
            ..*rule
        };
        // h·X′_j per stage and state.
        let mut hdx = std::mem::take(&mut system.stages);
        hdx.resize(SDIRK_STAGES * ns, 0.0);
        let mut stage_hist = std::mem::take(&mut system.stage_hist);
        stage_hist.resize(ns, History::default());
        for i in 0..SDIRK_STAGES {
            for (sh, h0) in stage_hist.iter_mut().zip(hist) {
                sh.x = h0.x;
            }
            for (j, &a_ij) in SDIRK_A[i][..i].iter().enumerate() {
                if a_ij == 0.0 {
                    continue;
                }
                let src = &hdx[j * ns..(j + 1) * ns];
                for (sh, &d) in stage_hist.iter_mut().zip(src) {
                    sh.x += a_ij * d;
                }
            }
            let (ti, stage_rule) = if i + 1 == SDIRK_STAGES {
                (t1, &stage_final)
            } else {
                (t0 + SDIRK_C[i] * ht, &stage_fast)
            };
            self.step(system, end, ti, hg, &stage_hist, stage_rule)?;
            let dst = &mut hdx[i * ns..(i + 1) * ns];
            for ((d, &x), sh) in dst.iter_mut().zip(&end.x).zip(&stage_hist) {
                *d = (x - sh.x) * inv_gamma;
            }
        }
        // Filtered estimate (I − γhJ)⁻¹·(x_(n+1) − x̂_(n+1)): one homogeneous backward-Euler
        // stage from the raw difference with the stage factors. The raw difference of the
        // embedded solution, which is not stiffly accurate, is O(1) in the stiff modes (a
        // near-ideal transformer, τ = L_σ/R far below h) and would shrink the step to nothing;
        // the filter damps those modes by 1/(1 + γh/τ) and leaves the smooth ones (|γhλ| ≪ 1)
        // unchanged (Hairer & Wanner, *Solving ODEs II*, §IV.8, eq. (8.20); Shampine 1980).
        for ((sh, &ex), h0) in stage_hist.iter_mut().zip(&end.x).zip(hist) {
            sh.x = ex - h0.x;
        }
        for (j, &b_j) in SDIRK_B_EMBEDDED.iter().enumerate() {
            if b_j == 0.0 {
                continue;
            }
            let src = &hdx[j * ns..(j + 1) * ns];
            for (sh, &d) in stage_hist.iter_mut().zip(src) {
                sh.x -= b_j * d;
            }
        }
        let homogeneous = StepRule {
            drive: Drive::None,
            ..stage_fast
        };
        self.step(system, scratch, t1, hg, &stage_hist, &homogeneous)?;
        err.resize(ns, 0.0);
        for (e, &sx) in err.iter_mut().zip(&scratch.x) {
            *e = sx.abs();
        }
        (system.stages, system.stage_hist) = (hdx, stage_hist);
        Ok(())
    }

    /// The diode whose indicator is closest to zero (used when a located event instant is
    /// reached without a sign change).
    fn diode_nearest_zero(&self, t: f64, sol: &Sol, on: &[bool]) -> Option<usize> {
        self.diodes
            .iter()
            .filter_map(|&j| self.indicator(t, sol, j, on[j]).map(|g| (g.abs(), j)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, j)| j)
    }
}

/// The first multiple k·`period` (s) more than 1e-9·`period` after `t` (s); +∞ for an infinite
/// period.
fn next_multiple(t: f64, period: f64) -> f64 {
    if !period.is_finite() {
        return f64::INFINITY;
    }
    let mut e = ((t / period).floor() + 1.0) * period;
    if e <= t + 1e-9 * period {
        e += period;
    }
    e
}

/// Appends the state changes between `before_on` and `on` at time `t` (s).
#[allow(clippy::too_many_arguments)]
fn push_events(
    res: &mut SwitchingResult,
    eng: &Engine,
    t: f64,
    before: &Sol,
    before_on: &[bool],
    after: &Sol,
    on: &[bool],
    opts: &SwitchingOptions,
) {
    if t < opts.record_from {
        return;
    }
    for j in 0..on.len() {
        if on[j] == before_on[j] {
            continue;
        }
        let (current, voltage) = if on[j] {
            (after.i()[j], eng.ev(before, j))
        } else {
            (before.i()[j], eng.ev(after, j))
        };
        res.events.push(SwitchingEvent {
            t,
            element: j,
            on: on[j],
            current,
            voltage,
        });
    }
}

/// The integrated quantities at the last points of the current segment, for the error estimate of the
/// trapezoidal rule: the third divided difference f[t₀,…,t₃] of the last three points and the candidate
/// point. With only three points (segment start, one step, candidate) the Hermite form f[t₀,t₀,t₁,t₂]
/// uses the exact derivative at the segment start.
///
/// The points are consecutive steps, so the node distances are sums of the step lengths the
/// integration took, not differences of the rounded time points (which differ from a ladder step by up
/// to half an ulp of t; divided by h³ that rounding would be noise in the LTE estimate).
#[derive(Default)]
struct SegmentPoints {
    /// Values per state at the last three points, oldest first.
    x: [Vec<f64>; 3],
    /// Lengths (s) of the steps from `x[0]` to `x[1]` and from `x[1]` to `x[2]`.
    h: [f64; 2],
    /// Points in the segment (count, at most 3: the last ones of `x`).
    n: usize,
    /// Derivative per state at the segment start.
    d0: Vec<f64>,
}

impl SegmentPoints {
    /// Starts a segment at the values `x` with the derivatives `d0`.
    fn start(&mut self, x: impl Iterator<Item = f64>, d0: impl Iterator<Item = f64>) {
        self.n = 1;
        self.x[2].clear();
        self.x[2].extend(x);
        self.d0.clear();
        self.d0.extend(d0);
    }

    /// Appends the point `x` at the end of a step of length `h` (s).
    fn push(&mut self, h: f64, x: impl Iterator<Item = f64>) {
        self.x.rotate_left(1);
        self.x[2].clear();
        self.x[2].extend(x);
        self.h = [self.h[1], h];
        self.n = (self.n + 1).min(3);
    }

    /// Appends the slice `x` at the end of a step of length `h` (s) via direct copy.
    fn push_slice(&mut self, h: f64, x: &[f64]) {
        self.x.rotate_left(1);
        self.x[2].resize(x.len(), 0.0);
        self.x[2].copy_from_slice(x);
        self.h = [self.h[1], h];
        self.n = (self.n + 1).min(3);
    }

    /// Weights of the third divided difference with a candidate point after a step of length `h` (s):
    /// of the differences between consecutive points, the candidate last, and of the derivative at the
    /// segment start. Needs two points.
    fn weights(&self, h: f64) -> [f64; 4] {
        let [h1, h2] = self.h;
        if self.n >= 3 {
            let (s12, s23, all) = (h1 + h2, h2 + h, h1 + h2 + h);
            [
                1.0 / (h1 * s12 * all),
                -(1.0 / s12 + 1.0 / s23) / (h2 * all),
                1.0 / (h * s23 * all),
                0.0,
            ]
        } else {
            // Nodes t0, t0, t1, t2.
            let all = h2 + h;
            [
                0.0,
                -(1.0 / h2 + 1.0 / all) / (h2 * all),
                1.0 / (h * all * all),
                1.0 / (h2 * all),
            ]
        }
    }

    /// Third divided difference of the state `k` with the candidate value `x` and the
    /// [`Self::weights`] `w`.
    fn dd3(&self, k: usize, x: f64, w: &[f64; 4]) -> f64 {
        let (x1, x2) = (self.x[1][k], self.x[2][k]);
        let first = if self.n >= 3 {
            w[0] * (x1 - self.x[0][k])
        } else {
            w[3] * self.d0[k]
        };
        first + w[1] * (x2 - x1) + w[2] * (x - x2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Waveform;

    #[test]
    fn pwm_edges_and_states() {
        // T = 10 µs, D = 0.3, dead time 1 µs: high side on [1, 3) µs, low side on [4, 10) µs.
        let hs = Pwm {
            t_dead: 1e-6,
            ..Pwm::new(1e5, 0.3)
        };
        let ls = hs.complement();
        assert!(!hs.is_on(0.5e-6) && hs.is_on(2e-6) && !hs.is_on(3.5e-6));
        assert!(!ls.is_on(3.5e-6) && ls.is_on(5e-6) && !ls.is_on(10.5e-6));
        assert!((hs.next_edge(0.0) - 1e-6).abs() < 1e-18);
        assert!((hs.next_edge(1e-6) - 3e-6).abs() < 1e-18);
        assert!((ls.next_edge(3e-6) - 4e-6).abs() < 1e-18);
        assert!((ls.next_edge(4e-6) - 10e-6).abs() < 1e-18);
        assert!(hs.validate("S").is_ok());
        let bad = Pwm {
            t_dead: 3e-6,
            ..hs.clone()
        };
        assert!(bad.validate("S").is_err());
    }

    #[test]
    fn fixed_step_analyses_reject_switches() {
        let mut c = Circuit::new();
        let a = c.add_node("a");
        c.resistor("R", a, NodeId::GROUND, 1.0)
            .diode("D", a, NodeId::GROUND, 0.0, 1e6, 0.7);
        assert!(matches!(
            c.dc_operating_point(),
            Err(Error::InvalidParameter(_))
        ));
    }

    /// Buck converter with a diode at 100 kHz: V = 40 V, D = 0.3, L = 50 µH, C = 10 µF, R = 4 Ω.
    fn buck() -> Circuit {
        let mut c = Circuit::new();
        let [p, sw, out] = ["p", "sw", "out"].map(|n| c.add_node(n));
        let gate = Pwm {
            t_dead: 1e-7,
            ..Pwm::new(1e5, 0.3)
        };
        c.voltage_source("V", p, NodeId::GROUND, Waveform::Dc { value: 40.0 })
            .switch("S", p, sw, 20e-3, 1e8, gate)
            .diode("D", NodeId::GROUND, sw, 10e-3, 1e8, 0.7)
            .inductor("L", sw, out, 50e-6, 1.0)
            .capacitor("C", out, NodeId::GROUND, 10e-6, 11.0)
            .resistor("R", out, NodeId::GROUND, 4.0);
        c
    }

    /// A circuit without elements has nothing to solve, and no map is built for it.
    #[test]
    fn an_empty_circuit_runs() {
        let o = SwitchingOptions::new(1e-3, 1e-5);
        let r = Circuit::new().switching_transient(&o, None).unwrap();
        assert!(r.times.len() > 100 && r.final_state.is_empty());
    }

    /// A run that keeps two waveforms: they, the steps, the events and the final state are those of the
    /// run that keeps all; the others are absent, and what needs them says so.
    #[test]
    fn recording_keeps_the_run_and_only_the_chosen_waveforms() {
        let c = buck();
        let o = SwitchingOptions::new(60e-6, 5e-7);
        let all = c.switching_transient(&o, None).unwrap();
        let run = |rec: &Recording| {
            c.switching_transient_recorded(&o, None, rec, &mut |_| Control::Continue)
        };
        let out = NodeId(3);
        let some = run(&Recording::none()
            .voltage(out)
            .voltage(NodeId::GROUND)
            .current(2))
        .unwrap();
        assert_eq!(some.times, all.times);
        assert_eq!(some.events, all.events);
        assert!(!all.events.is_empty());
        assert_eq!(some.final_state, all.final_state);
        assert_eq!(some.linear_solves, all.linear_solves);
        assert_eq!(some.voltage(out), all.voltage(out));
        assert_eq!(some.voltage(NodeId::GROUND), all.voltage(NodeId::GROUND));
        assert_eq!(some.current(&c, "D"), all.current(&c, "D"));
        assert_eq!(some.on_states[2], all.on_states[2]);
        assert!(some.voltage(NodeId(1)).is_empty() && some.element_voltage(&c, 1).is_empty());
        assert!(some.current(&c, "L").is_none() && all.current(&c, "L").is_some());
        assert!(some.on_states[1].is_empty());
        // R lies between a recorded node and ground, but its current was not recorded.
        for j in 0..c.elements.len() {
            assert!(some.average_power(&c, j, 0.0, 60e-6).is_err(), "{j}");
        }
        let with_r = run(&Recording::none().voltage(out).current(5)).unwrap();
        assert_eq!(
            with_r.average_power(&c, 5, 0.0, 60e-6).unwrap(),
            all.average_power(&c, 5, 0.0, 60e-6).unwrap()
        );
        let losses = |r| super::super::losses::circuit_losses(&c, r, (0.0, 60e-6), &[], &[]);
        assert!(losses(&all).is_ok());
        assert!(matches!(losses(&some), Err(Error::InvalidParameter(_))));
        let mut network = crate::thermal::ThermalNetwork::new(1);
        network.add_resistance(Some(0), None, 1.0).unwrap();
        let thermal = super::super::electro_thermal::CircuitThermal {
            network,
            device_nodes: vec![],
            t_ambient: 25.0,
            options: Default::default(),
        };
        let t_j = |r| {
            super::super::thermal_run::periodic_junction_temperature(
                &c,
                r,
                &[],
                &[],
                &thermal,
                1e-5,
                &[0],
            )
        };
        let e = t_j(&some).unwrap_err();
        assert!(
            matches!(&e, Error::InvalidParameter(m) if m.contains("recorded")),
            "{e}"
        );
        let none = run(&Recording::none()).unwrap();
        assert_eq!((none.times, none.final_state), (all.times, all.final_state));
        // A node or an element of another circuit.
        assert!(run(&Recording::none().voltage(NodeId(4))).is_err());
        assert!(run(&Recording::none().current(6)).is_err());
    }

    /// The limit of the stored values counts the kept waveforms: with one of nine (3 nodes and 6
    /// elements) and the time, a fifth of the values.
    #[test]
    fn recording_limit_counts_the_kept_waveforms() {
        let c = buck();
        let o = SwitchingOptions::new(60e-6, 5e-7);
        let points = c.switching_transient(&o, None).unwrap().times.len();
        let run = |recording: Option<&Recording>, max_values: usize| {
            let setup = RunSetup {
                recording,
                ..RunSetup::default()
            };
            c.run_switching(&o, None, setup, &mut |_| Control::Continue, max_values)
        };
        let one = Recording::none().voltage(NodeId(3));
        let limit = 3 * points;
        assert!(run(Some(&one), limit).is_ok());
        assert!(run(None, limit).is_err());
        assert!(run(Some(&one), points).is_err());
    }

    /// Two sources of different frequency, a current source J·sin(ω₁t) at the node of R₁ ∥ C and a voltage
    /// source V·sin(ω₂t) behind R₂, beside a chopper that keeps the trapezoidal rule and the maps of
    /// recurring steps ([`super::super::step_map`]) in use. Closed form by superposition, with
    /// G = 1/R₁ + 1/R₂: v = Im[J·e^{jω₁t}/(G + jω₁C) + V/R₂·e^{jω₂t}/(G + jω₂C)] − v_p(0)·e^{−Gt/C}. The
    /// currents of the sources are not states: they follow the time of each point.
    #[test]
    fn mapped_steps_follow_two_sources_in_closed_form() {
        let (j, v, r1, r2, cap) = (0.5, 20.0, 10.0, 30.0, 2e-6);
        let (w1, w2) = [3e3, 7e3].map(|f| std::f64::consts::TAU * f).into();
        let sine = |amplitude, w: f64| Waveform::Sine {
            offset: 0.0,
            amplitude,
            f: w / std::f64::consts::TAU,
            phase: 0.0,
        };
        let mut c = Circuit::new();
        let [a, b, p, q] = ["a", "b", "p", "q"].map(|n| c.add_node(n));
        c.current_source("J", NodeId::GROUND, a, sine(j, w1))
            .resistor("R1", a, NodeId::GROUND, r1)
            .capacitor("C", a, NodeId::GROUND, cap, 0.0)
            .voltage_source("V", b, NodeId::GROUND, sine(v, w2))
            .resistor("R2", b, a, r2)
            .voltage_source("Vdc", p, NodeId::GROUND, Waveform::Dc { value: 5.0 })
            .switch("S", p, q, 0.1, 1e6, Pwm::new(5e4, 0.5))
            .resistor("RS", q, NodeId::GROUND, 10.0);
        let mut o = SwitchingOptions::new(1e-3, 2e-7);
        o.rel_tol = 1e-8;
        let r = c.switching_transient(&o, None).unwrap();
        // Each system with 1 state, its derivative, the constant and 2 varying sources as inputs is used
        // more often than it has inputs, so that it gets its map.
        assert!(r.factorizations * 5 < r.steps_accepted, "{r:?}");
        let g = 1.0 / r1 + 1.0 / r2;
        // Im[A·e^{jωt}/(G + jωC)] = A·(G·sin ωt − ωC·cos ωt)/(G² + (ωC)²).
        let part = |a: f64, w: f64, t: f64| {
            let b = w * cap;
            a * (g * (w * t).sin() - b * (w * t).cos()) / (g * g + b * b)
        };
        let forced = |t: f64| part(j, w1, t) + part(v / r2, w2, t);
        let (va, i_r2) = (r.voltage(a), r.current(&c, "R2").unwrap());
        for (k, &t) in r.times.iter().enumerate() {
            let want = forced(t) - forced(0.0) * (-g * t / cap).exp();
            // The local errors, 1e-8 of the peak of 3.6 V in each of some 5000 steps, add up to at most
            // 2e-4 V; most decay with the time constant of 15 µs.
            assert!((va[k] - want).abs() < 2e-5, "t = {t}: {} {want}", va[k]);
            let i_j = r.current(&c, "J").unwrap()[k];
            assert!((i_j - j * (w1 * t).sin()).abs() < 1e-12, "t = {t}: {i_j}");
            let i2 = (v * (w2 * t).sin() - va[k]) / r2;
            assert!((i_r2[k] - i2).abs() < 1e-9, "t = {t}: {} {i2}", i_r2[k]);
        }
    }

    /// A run of two periods equals two runs of one period, the second continued from the end of the
    /// first with its factors: the same points, waveforms and events, also those of the gate edge at
    /// the period boundary.
    #[test]
    fn continued_run_equals_the_uninterrupted_one() {
        let mut c = buck();
        if let ElementKind::Switch { gate, .. } = &mut c.elements[1].kind {
            gate.t_dead = 0.0; // turn-on exactly at the period boundary
        }
        let t = 1e-5;
        let options = |t_start: f64, t_stop: f64| SwitchingOptions {
            t_start,
            t_break: t,
            ..SwitchingOptions::new(t_stop, t / 40.0)
        };
        let whole = c.switching_transient(&options(0.0, 2.0 * t), None).unwrap();
        let mut cache = RunCache::default();
        let mut run = |o: &SwitchingOptions, x0: Option<&[f64]>, after: Option<&RunEnd>| {
            let setup = RunSetup {
                cache: Some(&mut cache),
                after,
                ..RunSetup::default()
            };
            let go = &mut |_: Progress| Control::Continue;
            c.run_switching(o, x0, setup, go, MAX_RECORDED_VALUES)
                .unwrap()
        };
        let first = run(&options(0.0, t), None, None);
        let x = first.waveforms.final_state.clone();
        let second = run(&options(t, 2.0 * t), Some(&x), Some(&first.end)).waveforms;
        assert!(second.factorizations < first.waveforms.factorizations);
        let from = whole.times.iter().position(|&s| s == t).unwrap();
        assert_eq!(second.times, whole.times[from..]);
        assert_eq!(second.on_states[1], whole.on_states[1][from..]);
        for j in 0..c.elements.len() {
            let (x, y) = (
                &second.element_currents[j],
                &whole.element_currents[j][from..],
            );
            for (x, y) in x.iter().zip(y) {
                assert!((x - y).abs() < 1e-10, "element {j}: {x} {y}");
            }
        }
        let late: Vec<_> = whole.events.iter().filter(|e| e.t >= t).collect();
        assert_eq!(second.events.len(), late.len());
        assert_eq!((late[0].t, late[0].element, late[0].on), (t, 1, true));
        for (x, y) in second.events.iter().zip(late) {
            assert_eq!((x.element, x.on), (y.element, y.on));
            assert!((x.t - y.t).abs() < 1e-15);
            assert!((x.current - y.current).abs() < 1e-9 && (x.voltage - y.voltage).abs() < 1e-7);
        }
    }

    /// Full-bridge rectifier of a sine source into an R–L load: the diodes of a pair are in
    /// series, so they change state together (one event time per pair, no chatter), and the
    /// load current averages to the full-wave rectified mean 2·V̂/(π·R) (closed form of the
    /// ideal bridge in continuous conduction, Mohan, Undeland & Robbins, *Power Electronics*,
    /// 3rd ed., ch. 5).
    #[test]
    fn bridge_rectifier_pairs_switch_together() {
        let (v_pk, f, r, l) = (10.0, 1e3, 10.0, 10e-3);
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let (s, p, m, q) = (
            c.add_node("s"),
            c.add_node("p"),
            c.add_node("m"),
            c.add_node("q"),
        );
        c.voltage_source(
            "V",
            s,
            g,
            Waveform::Sine {
                offset: 0.0,
                amplitude: v_pk,
                f,
                phase: 0.0,
            },
        )
        .diode("D1", s, p, 1e-4, 1e9, 0.0)
        .diode("D2", m, s, 1e-4, 1e9, 0.0)
        .diode("D3", g, p, 1e-4, 1e9, 0.0)
        .diode("D4", m, g, 1e-4, 1e9, 0.0)
        .inductor("L", p, q, l, 2.0 * v_pk / (std::f64::consts::PI * r))
        .resistor("R", q, m, r);
        let mut opts = SwitchingOptions::new(10.0 / f, 1.0 / (200.0 * f));
        opts.t_break = 0.5 / f;
        let res = c.switching_transient(&opts, None).unwrap();
        // Group the events by time: each group holds whole pairs (D1 with D4, D2 with D3).
        let name = |e: &SwitchingEvent| c.elements[e.element].name.clone();
        let mut k = 0;
        while k < res.events.len() {
            let t = res.events[k].t;
            let group: Vec<_> = res.events[k..]
                .iter()
                .take_while(|e| e.t == t)
                .map(|e| (name(e), e.on))
                .collect();
            for (n, on) in &group {
                let partner = match n.as_str() {
                    "D1" => "D4",
                    "D4" => "D1",
                    "D2" => "D3",
                    _ => "D2",
                };
                assert!(
                    group.iter().any(|(m, o)| m == partner && o == on),
                    "{n} changed alone at t = {t:e}: {group:?}"
                );
            }
            k += group.len();
        }
        // Ten periods: each diode turns on and off once per period.
        assert!(
            res.events.len() <= 4 * 2 * 11,
            "{} events",
            res.events.len()
        );
        // Mean load current over the last period (L/R = 1 ms: settled).
        let i = res.current(&c, "R").unwrap();
        let (t0, t1) = (9.0 / f, 10.0 / f);
        let mut q_int = 0.0;
        for j in 1..res.times.len() {
            if res.times[j - 1] >= t0 && res.times[j] <= t1 {
                q_int += 0.5 * (res.times[j] - res.times[j - 1]) * (i[j] + i[j - 1]);
            }
        }
        let want = 2.0 * v_pk / (std::f64::consts::PI * r);
        assert!(
            ((q_int / (t1 - t0)) - want).abs() < 1e-3 * want,
            "{} vs {want}",
            q_int / (t1 - t0)
        );
    }

    /// RC ladder of `n` sections (R in Ω, C in F each) driven by a DC source `v` (V) at node
    /// "n0" (`NodeId(1)`); section k ends at node "nk" (`NodeId(k + 1)`), capacitors start at
    /// 0 V.
    fn rc_ladder(n: usize, r: f64, c: f64, v: f64) -> Circuit {
        let mut ck = Circuit::new();
        let mut prev = ck.add_node("n0");
        ck.voltage_source("V1", prev, NodeId::GROUND, Waveform::Dc { value: v });
        for k in 1..=n {
            let node = ck.add_node(&format!("n{k}"));
            ck.resistor(&format!("R{k}"), prev, node, r).capacitor(
                &format!("C{k}"),
                node,
                NodeId::GROUND,
                c,
                0.0,
            );
            prev = node;
        }
        ck
    }

    /// Exact step response of that ladder at section `j` (1-based) and time `t` (s):
    /// C·dv/dt = −T·v/R + e₁·V/R with T = tridiag(−1, 2, −1) and T_NN = 1 (open end), so
    /// v(t) = V·(1 − Σ_k c_k·φ_k·e^(−λ_k·t/(RC))), with the eigenpairs λ_k = 2 − 2·cos θ_k,
    /// φ_k(j) = sin(j·θ_k), θ_k = (2k − 1)·π/(2N + 1) (k = 1 … N; the rows check by the sine
    /// sum formulas, the last one by sin((N + 1)θ_k) = sin(Nθ_k)), and c_k = (1·φ_k)/(φ_k·φ_k)
    /// the expansion of the uniform initial deviation −V·1 (Strang, *Introduction to Applied
    /// Mathematics*, §1.5 and §2.2, eigenvalues of the second-difference matrices).
    fn rc_ladder_exact(n: usize, rc: f64, v: f64, j: usize, t: f64) -> f64 {
        let mut sum = 0.0;
        for k in 1..=n {
            let th = (2 * k - 1) as f64 * std::f64::consts::PI / (2 * n + 1) as f64;
            let (mut dot, mut norm) = (0.0, 0.0);
            for i in 1..=n {
                let p = (i as f64 * th).sin();
                dot += p;
                norm += p * p;
            }
            let lambda = 2.0 - 2.0 * th.cos();
            sum += dot / norm * (j as f64 * th).sin() * (-lambda * t / rc).exp();
        }
        v * (1.0 - sum)
    }

    /// K2 (#249): on a smooth run the factors are reused. The RC ladder of the
    /// `benchmarks/xsim` case `rc-ladder-1000` (1000 sections, 1 ms, h_max = 1 µs,
    /// rel_tol = 1e-6) needed about 500 factorisations before (a new one whenever the step
    /// length changed by one bit); with the step ladder and the factor cache it needs at most
    /// 50. The waveform stays at the exact solution (`rc_ladder_exact`).
    #[test]
    fn rc_ladder_reuses_factors_and_matches_exact_solution() {
        let (n, r, c, v) = (1000, 10.0, 1e-6, 1.0);
        let ck = rc_ladder(n, r, c, v);
        let mut opts = SwitchingOptions::new(1e-3, 1e-6);
        opts.rel_tol = 1e-6;
        opts.abs_tol = 1e-9;
        let res = ck.switching_transient(&opts, None).unwrap();
        assert!(
            res.factorizations <= 50,
            "{} factorisations",
            res.factorizations
        );
        // One solve per trapezoidal step, three per attempt of the first step (step doubling:
        // every trapezoidal rejection here is a retaken first step), six per SDIRK4 step (#262:
        // the error-controlled steps at the start; five stages and the error filter), one for
        // the consistent start solution.
        let tr = res.steps_accepted + res.steps_rejected - res.steps_sdirk;
        assert!(
            res.linear_solves
                <= tr + 2 * (res.steps_rejected + 1) + (SDIRK_STAGES + 1) * res.steps_sdirk + 1,
            "{} solves for {} + {} steps ({} SDIRK4)",
            res.linear_solves,
            res.steps_accepted,
            res.steps_rejected,
            res.steps_sdirk
        );
        // dt_max forces 1000 steps; the error control at the start adds the rest.
        assert!(res.steps_accepted < 1600, "{} steps", res.steps_accepted);
        // Unknowns: 1001 node voltages and the source current; the factors of a ladder have
        // no fill beyond the tridiagonal band (L and U: at most 2 entries per column each).
        assert_eq!(res.matrix_dim, n + 2);
        assert!(
            res.nnz_lu > 0 && res.nnz_lu <= 4 * (n + 2),
            "{}",
            res.nnz_lu
        );
        // Tolerance 1e-5 V: the observed global error is about 2e-6 V (xsim rc-ladder-1000,
        // max over the grid); 1e-5 V is 1e-5 of the step and well below the case tolerance
        // of 1e-3.
        for j in [1, 5, 10] {
            for t in [2.5e-4, 5e-4, 1e-3] {
                let got = res.value_at(&res.voltage(NodeId(j + 1)), t);
                let want = rc_ladder_exact(n, r * c, v, j, t);
                assert!(
                    (got - want).abs() < 1e-5,
                    "v_{j}({t}) = {got}, exact {want}"
                );
            }
        }
    }

    /// K2 (#249): a switched run reuses its factors too (one factorisation per step before).
    /// Synchronous buck leg with ideal switches into an R–L load; in the periodic steady state
    /// the mean inductor voltage is zero, so the mean current is D·V_in/R exactly (volt-second
    /// balance, Mohan, Undeland & Robbins, *Power Electronics*, 3rd ed., §7.3).
    #[test]
    fn switched_run_reuses_factors() {
        let (v_in, d, f_sw, l, r) = (48.0, 0.25, 100e3, 10e-6, 1.0);
        let mut c = Circuit::new();
        let g = NodeId::GROUND;
        let (vin, sw, out) = (c.add_node("vin"), c.add_node("sw"), c.add_node("out"));
        let gate = Pwm::new(f_sw, d);
        c.voltage_source("V", vin, g, Waveform::Dc { value: v_in })
            .switch("S_hi", vin, sw, 0.0, 1e6, gate.clone())
            .switch("S_lo", sw, g, 0.0, 1e6, gate.complement())
            .inductor("L", sw, out, l, 0.0)
            .resistor("R", out, g, r);
        let periods = 40.0;
        let mut opts = SwitchingOptions::new(periods / f_sw, 0.01 / f_sw);
        opts.rel_tol = 1e-6;
        let res = c.switching_transient(&opts, None).unwrap();
        // About 80 gate edges; the steps between them repeat every period.
        assert!(
            20 * res.factorizations <= res.steps_accepted,
            "{} factorisations for {} steps",
            res.factorizations,
            res.steps_accepted
        );
        // τ = L/R = one period: after 39 periods the start transient is e^-39 ≈ 1e-17.
        let i = res.current(&c, "L").unwrap();
        let (t0, t1) = ((periods - 1.0) / f_sw, periods / f_sw);
        let mean = res.integrate(i, None, t0, t1) / (t1 - t0);
        let want = d * v_in / r;
        assert!((mean - want).abs() < 1e-4 * want, "{mean} A vs {want} A");
    }

    /// With `t_break` = T every period of a run is the same function of its start state
    /// (module docs, "Period restart"), also with steps of exact ladder length: the second
    /// period of a two-period run equals a one-period run from the state at T. A sine-driven
    /// RC with T = 10 ms and h_max = 1 µs takes 10 000 steps per period, where the rounding of
    /// a global clock t + h (an ulp of 1e-2 s is 1.7e-18 s) would differ between the periods.
    #[test]
    fn second_period_repeats_the_period_map() {
        let (f, r, cap) = (100.0, 1e3, 1e-6);
        let mut c = Circuit::new();
        let (s, o) = (c.add_node("s"), c.add_node("o"));
        let src = Waveform::Sine {
            offset: 0.0,
            amplitude: 10.0,
            f,
            phase: 0.3,
        };
        c.voltage_source("V", s, NodeId::GROUND, src)
            .resistor("R", s, o, r)
            .capacitor("C", o, NodeId::GROUND, cap, 0.0);
        let t = 1.0 / f;
        let mut opts = SwitchingOptions::new(2.0 * t, 1e-6);
        opts.t_break = t;
        let two = c.switching_transient(&opts, Some(&[1.0])).unwrap();
        let k = two.times.partition_point(|&s| s < t);
        let v = two.voltage(o);
        let one = c
            .switching_transient(&SwitchingOptions { t_stop: t, ..opts }, Some(&[v[k]]))
            .unwrap();
        let d = (one.final_state[0] - two.final_state[0]).abs();
        assert!(d <= 1e-13 * v[k].abs().max(1.0), "{d:e} V");
    }

    #[test]
    fn step_ladder_is_exact_and_floors() {
        let h_max = 1e-6;
        for k in 0..60 {
            assert_eq!(ladder_step(k + 2, h_max), 0.5 * ladder_step(k, h_max));
            let hk = ladder_step(k, h_max);
            assert_eq!(ladder_floor(hk, h_max), hk);
            // Just below a ladder step: the next lower one.
            assert_eq!(
                ladder_floor(hk * (1.0 - 1e-12), h_max),
                ladder_step(k + 1, h_max)
            );
        }
        assert!((ladder_step(1, h_max) - h_max / 2f64.sqrt()).abs() < 1e-15 * h_max);
        assert_eq!(ladder_floor(3.0 * h_max, h_max), h_max);
        assert_eq!(ladder_floor(0.0, h_max), 0.0);
        assert_eq!(ladder_floor(f64::NAN, h_max), 0.0);
    }

    #[test]
    fn dd3_of_cubic() {
        // x = t³: third divided difference 1 on any nodes; Hermite with x'(0) = 0 too. Points
        // are (step length, value): nodes 0, 0.5, 1.2 (and 2.0).
        let f = |t: f64| t * t * t;
        let dd3 = |s: &[(f64, f64)], p: (f64, f64), d0: f64| {
            let mut seg = SegmentPoints::default();
            seg.start([s[0].1].into_iter(), [d0].into_iter());
            for &(h, x) in &s[1..] {
                seg.push(h, [x].into_iter());
            }
            seg.dd3(0, p.1, &seg.weights(p.0))
        };
        let s = [(0.0, 0.0), (0.5, f(0.5)), (0.7, f(1.2))];
        assert!((dd3(&s, (0.8, f(2.0)), 0.0) - 1.0).abs() < 1e-12);
        assert!((dd3(&s[..2], (0.7, f(1.2)), 0.0) - 1.0).abs() < 1e-12);
        // The derivative at the segment start counts: x = t³ + 2t from t = 0.
        let g = |t: f64| f(t) + 2.0 * t;
        let s = [(0.0, 0.0), (0.5, g(0.5))];
        assert!((dd3(&s, (0.7, g(1.2)), 2.0) - 1.0).abs() < 1e-12);
        // Only the last four points count: a far segment start changes nothing.
        let far = [
            (0.0, f(-50.0)),
            (50.0, f(0.0)),
            (0.5, f(0.5)),
            (0.7, f(1.2)),
        ];
        let near = [(0.0, f(0.0)), (0.5, f(0.5)), (0.7, f(1.2))];
        assert!((dd3(&far, (0.8, f(2.0)), 0.0) - dd3(&near, (0.8, f(2.0)), 0.0)).abs() < 1e-12);
    }

    /// #262: the SDIRK4 tableau satisfies the Runge–Kutta order conditions (Butcher trees,
    /// Hairer, Nørsett & Wanner I, §II.2, Table 2.2): the solution b = last row of A up to
    /// order 4, the embedded b̂ up to order 3 but not 4 (else the estimate would vanish); the
    /// row sums are c and the diagonal is γ (stiffly accurate: c_5 = 1).
    #[test]
    fn sdirk4_tableau_order_conditions() {
        let n = SDIRK_STAGES;
        let a = |i: usize, j: usize| {
            if i == j {
                SDIRK_GAMMA
            } else {
                SDIRK_A[i][j]
            }
        };
        for (i, ci) in SDIRK_C.iter().enumerate() {
            let row: f64 = (0..=i).map(|j| a(i, j)).sum();
            assert!((row - ci).abs() < 1e-15, "c_{i}");
        }
        assert_eq!(SDIRK_C[n - 1], 1.0);
        let b: Vec<f64> = (0..n).map(|j| a(n - 1, j)).collect();
        let c = SDIRK_C;
        let ac: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a(i, j) * c[j]).sum())
            .collect();
        let ac2: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a(i, j) * c[j] * c[j]).sum())
            .collect();
        let aac: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a(i, j) * ac[j]).sum())
            .collect();
        // Σ b_i·φ_i(tree) = 1/γ(tree) for the eight trees up to order 4.
        let conditions = |w: &[f64]| -> Vec<f64> {
            let s = |f: &dyn Fn(usize) -> f64| (0..n).map(|i| w[i] * f(i)).sum::<f64>();
            vec![
                s(&|_| 1.0) - 1.0,
                s(&|i| c[i]) - 1.0 / 2.0,
                s(&|i| c[i] * c[i]) - 1.0 / 3.0,
                s(&|i| ac[i]) - 1.0 / 6.0,
                s(&|i| c[i].powi(3)) - 1.0 / 4.0,
                s(&|i| c[i] * ac[i]) - 1.0 / 8.0,
                s(&|i| ac2[i]) - 1.0 / 12.0,
                s(&|i| aac[i]) - 1.0 / 24.0,
            ]
        };
        for (k, r) in conditions(&b).iter().enumerate() {
            assert!(r.abs() < 1e-13, "b, condition {k}: {r}");
        }
        let rh = conditions(&SDIRK_B_EMBEDDED);
        for (k, r) in rh[..4].iter().enumerate() {
            assert!(r.abs() < 1e-13, "b̂, condition {k}: {r}");
        }
        assert!(rh[4..].iter().any(|r| r.abs() > 1e-3), "b̂ is of order 4");
        // L-stability: R(∞) = 1 − bᵀA⁻¹1 = 0 for a stiffly accurate method with invertible A
        // (Hairer & Wanner II, Prop. IV.3.8); checked by solving A·z = 1 (lower triangular).
        let mut z = [0.0; SDIRK_STAGES];
        for i in 0..n {
            z[i] = (1.0 - (0..i).map(|j| a(i, j) * z[j]).sum::<f64>()) / a(i, i);
        }
        let r_inf = 1.0 - (0..n).map(|j| b[j] * z[j]).sum::<f64>();
        assert!(r_inf.abs() < 1e-12, "R(∞) = {r_inf}");
    }

    fn result_with(times: Vec<f64>) -> SwitchingResult {
        SwitchingResult {
            times,
            node_voltages: Vec::new(),
            element_currents: Vec::new(),
            on_states: Vec::new(),
            events: Vec::new(),
            state_elements: Vec::new(),
            final_state: Vec::new(),
            steps_accepted: 0,
            steps_rejected: 0,
            steps_sdirk: 0,
            smooth_sources: true,
            late_events: 0,
            start_redistributed: false,
            abs_tol: 1e-9,
            factorizations: 0,
            linear_solves: 0,
            matrix_dim: 0,
            nnz_lu: 0,
        }
    }

    /// #262: the output interpolation reproduces a cubic exactly on non-uniform points,
    /// takes no point across an event (time listed twice) and falls back to linear
    /// interpolation where the spacing jumps by more than the ratio limit.
    #[test]
    fn interpolate_is_cubic_inside_a_segment() {
        let f = |t: f64| 2.0 - t + 0.5 * t * t - 0.25 * t * t * t;
        let ts = vec![0.0, 0.3, 0.5, 1.0, 1.4, 2.0, 2.5];
        let y: Vec<f64> = ts.iter().map(|&t| f(t)).collect();
        let res = result_with(ts);
        for t in [0.1, 0.45, 0.77, 1.2, 1.9, 2.3] {
            assert!((res.interpolate(&y, t) - f(t)).abs() < 1e-14, "t = {t}");
        }
        // Clamped outside, exact at the points.
        assert_eq!(res.interpolate(&y, -1.0), y[0]);
        assert_eq!(res.interpolate(&y, 3.0), y[6]);
        assert!((res.interpolate(&y, 1.4) - y[4]).abs() < 1e-15);
        // The running index of `interpolate_all` gives the same values, sorted or not.
        let ts = [-1.0, 0.1, 0.45, 0.45, 1.4, 2.3, 3.0, 0.77, 1.9];
        let all = res.interpolate_all(&y, &ts);
        for (t, v) in ts.iter().zip(&all) {
            assert_eq!(*v, res.interpolate(&y, *t), "t = {t}");
        }

        // An event at t = 1 (left limit 0, right limit 10, then constant 10): left of it the
        // interpolant sees only the zeros, right of it only the tens.
        let ts = vec![0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.25, 1.5, 1.75];
        let y = vec![0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0];
        let res = result_with(ts);
        assert_eq!(res.interpolate(&y, 0.9), 0.0);
        assert_eq!(res.interpolate(&y, 1.1), 10.0);
        assert_eq!(res.interpolate(&y, 1.0), 10.0);

        // A point 1e-3 after a step of length 1 (ratio 1000 > 8) is not taken: linear between
        // the two points of the step, whatever the far points hold.
        let ts = vec![0.0, 1.0, 1.001, 1.002];
        let y = vec![0.0, 1.0, 5.0, -7.0];
        let res = result_with(ts);
        assert!((res.interpolate(&y, 0.5) - 0.5).abs() < 1e-15);
    }

    /// v2.11.0 §2 "average_power": P = V²/R for DC (10 V on 2 Ω → 50 W) and P = V̂²/(2R) for
    /// a sine over one period (10 V amplitude on 5 Ω → 10 W), Ohm's law; t_b ≤ t_a is an
    /// error, as is an unknown element index.
    #[test]
    fn average_power_of_resistors() {
        let g = NodeId::GROUND;
        let mut c = Circuit::new();
        let a = c.add_node("a");
        c.voltage_source("V", a, g, Waveform::Dc { value: 10.0 })
            .resistor("R", a, g, 2.0);
        let res = c
            .switching_transient(&SwitchingOptions::new(1e-3, 1e-4), None)
            .unwrap();
        let p = res.average_power(&c, 1, 0.0, 1e-3).unwrap();
        assert!((p - 50.0).abs() < 1e-9 * 50.0, "{p} W");
        let p_src = res.average_power(&c, 0, 2e-4, 7e-4).unwrap();
        assert!((p_src + 50.0).abs() < 1e-9 * 50.0, "{p_src} W");
        assert!(res.average_power(&c, 1, 5e-4, 5e-4).is_err());
        assert!(res.average_power(&c, 1, 6e-4, 5e-4).is_err());
        assert!(res.average_power(&c, 1, f64::NAN, 5e-4).is_err());
        assert!(res.average_power(&c, 2, 0.0, 1e-3).is_err());

        let f = 50.0;
        let mut c = Circuit::new();
        let a = c.add_node("a");
        let src = Waveform::Sine {
            offset: 0.0,
            amplitude: 10.0,
            f,
            phase: 0.0,
        };
        c.voltage_source("V", a, g, src).resistor("R", a, g, 5.0);
        let res = c
            .switching_transient(&SwitchingOptions::new(1.0 / f, 1e-3 / f), None)
            .unwrap();
        let p = res.average_power(&c, 1, 0.0, 1.0 / f).unwrap();
        // 1e-5: time discretisation of the transient at h = T/1000 (the exact value is 10 W).
        assert!((p - 10.0).abs() < 1e-5 * 10.0, "{p} W");
    }

    fn too_many(r: Result<impl std::fmt::Debug>) {
        match r {
            Err(Error::InvalidParameter(m)) => {
                assert!(m.contains("stored values") || m.contains("steps"), "{m}")
            }
            other => panic!("{other:?}"),
        }
    }

    /// A run that cannot fit is refused before the first step and before memory is reserved.
    #[test]
    fn runs_over_the_memory_limit_are_refused_up_front() {
        let steps = std::cell::Cell::new(0);
        let run = |c: &Circuit, o: &SwitchingOptions| {
            c.switching_transient_observed(o, None, &mut |_| {
                steps.set(steps.get() + 1);
                Control::Stop
            })
        };
        // 1e10 steps; then 1e6 steps x 242 values = 2.4e8 > 2^27 = 1.3e8.
        too_many(run(
            &rc_ladder(1, 1.0, 1e-6, 1.0),
            &SwitchingOptions::new(1000.0, 1e-7),
        ));
        let long = SwitchingOptions::new(1.0, 1e-6);
        too_many(run(&rc_ladder(80, 1.0, 1e-6, 1.0), &long));
        assert_eq!(steps.get(), 0);
        // The same run fits when only its end is recorded: it starts (and is stopped here).
        let end = SwitchingOptions {
            record_from: 0.99,
            ..long
        };
        assert!(matches!(
            run(&rc_ladder(80, 1.0, 1e-6, 1.0), &end),
            Err(Error::Cancelled)
        ));
        assert_eq!(steps.get(), 1);
    }

    /// The error control may take far shorter steps than `h_max`: the limit also holds there.
    #[test]
    fn the_memory_limit_holds_during_the_run() {
        let c = rc_ladder(2, 1.0, 1e-6, 1.0);
        let o = SwitchingOptions {
            rel_tol: 1e-9,
            ..SwitchingOptions::new(1e-4, 1e-4)
        };
        let full = c.switching_transient(&o, None).unwrap();
        // Values per point: time, 3 nodes, 5 elements.
        let values = 9 * full.times.len();
        assert!(full.times.len() > 20, "{}", full.times.len());
        let run = |max| {
            let setup = RunSetup::default();
            c.run_switching(&o, None, setup, &mut |_| Control::Continue, max)
                .map(|r| r.waveforms)
        };
        assert_eq!(run(values).unwrap(), full);
        too_many(run(values / 2));
    }

    #[test]
    fn the_scratch_factors_are_limited_in_number_and_size() {
        // Dense factors of a unit matrix: n² stored entries.
        let slot = |bits: u64, n: usize| {
            let mut a = vec![0.0; n * n];
            a.iter_mut().step_by(n + 1).for_each(|d| *d = 1.0);
            ScratchSlot {
                method: StepMethod::Trapezoidal,
                on: SwitchKey::from_slice(&[], 0),
                segments: Vec::new(),
                bits,
                lu: Lu::factor_dense(a, n).unwrap(),
            }
        };
        let kept = |pool: &[ScratchSlot]| pool.iter().map(|s| s.bits).collect::<Vec<_>>();
        let mut pool = Vec::new();
        for k in 0..SCRATCH_LU_ENTRIES as u64 + 3 {
            make_scratch_room(&mut pool, 4);
            pool.push(slot(k, 2));
        }
        // The last ones.
        assert_eq!(
            kept(&pool),
            (3..SCRATCH_LU_ENTRIES as u64 + 3).collect::<Vec<_>>()
        );
        // Large factors leave room for fewer, one that is larger than the limit for none.
        make_scratch_room(&mut pool, LU_CACHE_MAX_NNZ - 8);
        assert_eq!(pool.len(), 2);
        make_scratch_room(&mut pool, LU_CACHE_MAX_NNZ + 1);
        assert!(pool.is_empty());
    }

    #[test]
    fn switch_key_handles_more_than_64_elements_and_length_mismatch() {
        let mut a = vec![false; 70];
        a[0] = true;
        a[63] = true;
        a[64] = true;
        a[69] = true;
        let key = SwitchKey::from_slice(&a, pack_switch_mask(&a));
        assert!(key.matches(&a, pack_switch_mask(&a)));

        let mut b = a.clone();
        b[64] = false;
        assert!(!key.matches(&b, pack_switch_mask(&b)));

        let short = a[..10].to_vec();
        assert!(!key.matches(&short, pack_switch_mask(&short)));

        let short_key = SwitchKey::from_slice(&short, pack_switch_mask(&short));
        assert!(!short_key.matches(&a, pack_switch_mask(&a)));
    }

    #[test]
    fn integrate_where_and_interpolate_all_edge_cases() {
        let mut res = SwitchingResult {
            times: vec![0.0, 1.0, 1.0, 2.0, 3.0, 4.0],
            node_voltages: Vec::new(),
            element_currents: Vec::new(),
            on_states: Vec::new(),
            events: Vec::new(),
            state_elements: Vec::new(),
            final_state: Vec::new(),
            steps_accepted: 0,
            steps_rejected: 0,
            steps_sdirk: 0,
            smooth_sources: true,
            late_events: 0,
            start_redistributed: false,
            abs_tol: 1e-9,
            factorizations: 0,
            linear_solves: 0,
            matrix_dim: 0,
            nnz_lu: 0,
        };
        let u = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let w = vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        // Empty, reversed, out-of-range, and NaN bounds all return 0.
        assert_eq!(res.integrate(&u, None, 2.0, 2.0), 0.0);
        assert_eq!(res.integrate(&u, None, 3.0, 1.0), 0.0);
        assert_eq!(res.integrate(&u, None, 5.0, 6.0), 0.0);
        assert_eq!(res.integrate(&u, None, f64::NAN, 2.0), 0.0);
        assert_eq!(res.integrate(&u, Some(&w), 0.0, f64::NAN), 0.0);
        // Across duplicate event timestamp at t = 1:
        // [0, 1]: int t dt = 0.5; [1, 4]: int (t + 1) dt = [t^2/2 + t]_1^4 = 10.5.
        assert!((res.integrate(&u, None, 0.0, 4.0) - 11.0).abs() < 1e-12);
        // Partial sub-interval [1.5, 3.5]: int (t + 1)*2 dt = 2 * 7.0 = 14.0.
        assert!((res.integrate(&u, Some(&w), 1.5, 3.5) - 14.0).abs() < 1e-12);

        // Stencil caching in `interpolate_all` reproduces exact cubics across 3-point & 4-point stencils.
        res.times = vec![0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0];
        let cubic = |t: f64| t * t * t - 2.0 * t * t + 0.5 * t + 1.0;
        let quad = |t: f64| 3.0 * t * t - t + 2.0;
        let y: Vec<f64> = res
            .times
            .iter()
            .enumerate()
            .map(|(idx, &t)| if idx <= 4 { cubic(t) } else { quad(t) })
            .collect();
        // Multiple points inside the same 4-point step [1, 2] and 3-point step [4, 5].
        let query = vec![1.1, 1.4, 1.8, 4.2, 4.7, 5.3];
        let got = res.interpolate_all(&y, &query);
        for (&t, &v) in query.iter().zip(&got) {
            let want = if t < 4.0 { cubic(t) } else { quad(t) };
            assert!((v - want).abs() < 1e-11, "t={t}: {v} vs {want}");
        }
    }
}
