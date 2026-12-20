# Contributing

Issues and pull requests are welcome.

- Open pull requests against `main`.
- Before you send one, run `cargo test --workspace --locked` and the Python tests of the package you changed (`pytest python/<package>/tests`).
- Kernel changes (`crates/oeh-kernel`, `crates/oeh-admission`, `crates/oeh-rpc`, `crates/oeh-proto`) should keep the four invariants described in the OEH Atlas (`docs/atlas/invariants.html`): a brain moves the body only through an admitted proposal.
- By contributing you agree that your contribution is licensed under Apache-2.0.
