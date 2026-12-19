# jouleon-core

Physics core of Jouleon: the nodal (MNA) network solver with transient and periodic steady-state analysis, loss models for MOSFETs, IGBTs, diodes and magnetics, Foster/Cauer thermal models, electro-thermal coupling, mission profiles and the analytic converter topologies.

No I/O, no threads, no global state; builds for `aarch64-linux-android` and `wasm32-unknown-unknown`. Every model is verified against an independent closed form, literature value or reference solver.

## Licence

AGPL-3.0-or-later, with a commercial licence available; see
[LICENSING.md](https://github.com/jouleon/jouleon/blob/main/LICENSING.md).

Part of [Jouleon](https://github.com/jouleon/jouleon), electro-thermal loss simulation for power
electronics. Units are SI throughout (V, A, W, Ω, H, F, J, s, Hz, K/W); temperatures are in °C at
the API, temperature differences in K.
