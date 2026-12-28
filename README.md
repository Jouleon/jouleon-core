# jouleon-core

Physics core of Jouleon: the nodal (MNA) network solver with transient and periodic steady-state analysis (also with saturable inductors and voltage-dependent capacitors), loss models for MOSFETs, IGBTs, diodes and magnetics, Foster/Cauer thermal models, electro-thermal coupling, junction temperatures over time, mission profiles, the analytic converter topologies, inductances and capacitances computed from model parameters (`passives`), the conducted emission of a converter at artificial networks and an estimate of the radiated emission of its cables (`emc`).

No I/O, no threads, no global state; builds for `aarch64-linux-android` and `wasm32-unknown-unknown`. Every model is verified against an independent closed form, literature value or reference solver.

## Use

Jouleon's building blocks are obtained as Git dependencies on the tags of their public
repositories (crates.io follows later):

```toml
[dependencies]
jouleon-core = { git = "https://github.com/jouleon/jouleon-core", tag = "v3.0.0", version = "3.0.0" }
```

Versions follow SemVer; [CHANGELOG.md](CHANGELOG.md) lists the changes, and release-plz sets the
tags. Which crate versions make up a Jouleon release is recorded in the umbrella repo
[jouleon/jouleon](https://github.com/jouleon/jouleon) (`docs/releases/`).

## Development

`scripts/check.sh` runs the same checks as CI (fmt, clippy, tests, Android and WASM build check).
Rules for contributors and coding agents: [AGENTS.md](AGENTS.md) and the repository-wide
[AGENTS.md](https://github.com/jouleon/jouleon/blob/main/AGENTS.md) of the umbrella repo. To work
across several Jouleon repos at once, use `scripts/workspace.sh` there.

## Licence

AGPL-3.0-or-later, with a commercial licence available; see
[LICENSING.md](LICENSING.md).

Part of [Jouleon](https://github.com/jouleon/jouleon), electro-thermal loss simulation for power
electronics. Units are SI throughout (V, A, W, Ω, H, F, J, s, Hz, K/W); temperatures are in °C at
the API, temperature differences in K.
