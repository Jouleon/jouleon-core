# jouleon-core – agent notes

Owner role: `core-solver` · Full instructions: [docs/agents/implementation/core.md](https://github.com/jouleon/jouleon/blob/main/docs/agents/implementation/core.md)

- Physics core: nodal/MNA solver, loss models, thermal models, coupling, topologies (mode 1).
- No I/O, no global state, no threads, no printing. Must build for Android and later wasm32 and iOS.
- SI units; °C for temperatures at the API, K for differences. Units in every doc comment.
- Each formula cites its source; each new model has an independent verification test.
- Errors via `crate::Error`; never return NaN or inf silently.
- Public API is a contract: additive changes only, unless the task is an API-change task.
- Check: `scripts/check.sh` (fmt, clippy, tests, Android and WASM build check).

Repository-wide rules: [AGENTS.md](https://github.com/jouleon/jouleon/blob/main/AGENTS.md).
