# OpenEmbodied Harness (OEH)

OEH is an embodied agent operating system. Its core is a runtime governance kernel written in Rust: it sits above a robot's low-level bus and below the algorithms that decide what to do. Any brain, whether a vision-language-action policy, a large language model or an external agent shell, can move the robot only through a proposal that passes admission.

- **Architecture guide (OEH Atlas):** <https://openembodied.github.io/> (中文: <https://openembodied.github.io/index.zh.html>). The same pages are in [`docs/atlas/`](docs/atlas/).
- **Technical report:** *OpenEmbodiedHarness: Organizing General Agent Capabilities for Robot Manipulation*, OpenEmbodiedHarness Team.
- **Contributor:** Ruoshui Wang.
- **License:** Apache-2.0 ([LICENSE](LICENSE)).

## What is in this repository

This is a clean snapshot of the version evaluated in the technical report, without development history.

| Path | Contents |
|---|---|
| `crates/` | The Rust kernel: eight crates (`oeh-kernel`, `oeh-admission`, `oeh-brain`, `oeh-rpc`, `oeh-proto`, `oeh-distill`, `oeh-predict`, `oeh-cli`) |
| `python/oeh-sdk/` | Python SDK for the boundary protocol (JSON-RPC 2.0 over a Unix socket) |
| `python/oeh-plugins/` | Plugin host and registry |
| `python/oeh-policy/` | Policy runtime: chunk review, takeover programs, skills, general profile |
| `python/oeh-eval/` | Benchmark adapters, evaluation contracts and evidence logging |
| `python/oeh-backend-wallx/` | Client and server adapter for the WALL-OSS base policy |
| `bundles/`, `profiles/`, `wake/`, `providers/`, `task/` | Runtime profiles, wake policies, prompts and configuration |
| `docs/atlas/` | OEH Atlas, the architecture guide (English and Chinese) |
| `docs/general-trunk/` | Provenance ledger and generic skill cards of the general profile |

## Build and test

Requirements: a stable Rust toolchain and Python 3.11 or newer.

```bash
cargo build -p oeh-cli --locked
cargo test --workspace --locked
```

The Rust workspace has 797 tests (480 integration tests); all pass on this snapshot.

```bash
pip install -e python/oeh-sdk -e python/oeh-plugins -e python/oeh-policy -e python/oeh-eval -e python/oeh-backend-wallx
```

The bundled profiles `bundles/dev-mock.yaml` (no robot), `bundles/unitree-sim.yaml` and `bundles/unitree-real.yaml` start the kernel with a mock brain, a simulated G1 and a real G1 respectively.

## The evaluated configuration

The technical report evaluates one general configuration (DSH v0.1) on the 34 tasks of RoboDojo's four scored dimensions: a WALL-OSS-1.0-lite base policy proposes action chunks, an LLM reviewer supervises them at chunk boundaries and can take over with short programs over observation-only skills, and a local SAM3 service backs the open-vocabulary `locate` skill. On a 138-episode panel it reaches a four-dimension score of 54.75 (45.49% success) against 49.29 (39.93%) for the base policy alone. The decision-path files of this snapshot are byte-identical to the evaluated commit `979a0e88a` of the development repository.

## Citation

```bibtex
@techreport{oeh2026,
  title       = {OpenEmbodiedHarness: Organizing General Agent Capabilities for Robot Manipulation},
  author      = {{OpenEmbodiedHarness Team}},
  institution = {OpenEmbodied},
  year        = {2026},
  url         = {https://openembodied.github.io/}
}
```
