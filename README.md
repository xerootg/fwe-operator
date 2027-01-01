# fwe-operator

Kubernetes operator for [`fwe-engine`](https://github.com/xerootg/fwe-engine), managing model verification, routed-expert placement sets, node hardware capability status, canary digest checks, and serving rollouts across heterogeneous GPU and CPU nodes.

## Git-Owns-Intent Rule

Git holds all **decided** intent; the operator owns only **computed** runtime state:

- **Decided in Git (`spec`):** which model shards and store exist (`FweModel`), which nodes serve them, slot counts, context budgets, client classes, expert bank sizes, routing histograms (`FweExpertPlacement`), and the target rollout phase (`FweServing.spec.phase`: `Parked`, `Canary`, or `Serving`).
- **Computed by the operator (`status` and owned child resources):** per-file digest verification Jobs, deterministic expert placement set `ConfigMap`s, observed node capability snapshots (`FweNode`), generated serving `Deployment`s, canary digest verdicts, and router backend list updates.

The operator never writes back to Git and never edits user-authored `spec` fields.

## Workspace Layout and Crate Firewalls

All crates forbid `unsafe` code at compile time (`unsafe_code = "forbid"`).

- [`crates/fwe-place`](crates/fwe-place): Pure routed-expert placement planner (`f53place` port calling `fwe_core::expert_bank` for bank slot arithmetic) and `.set` / `.idx` / `plan.json` encoders. Carries zero Kubernetes, filesystem, or network I/O dependencies.
- [`crates/fwe-operator-api`](crates/fwe-operator-api): Custom Resource Definition types (`FweModel`, `FweServing`, `FweExpertPlacement`, `FweNode`) under API group `fwe.xerootg.github.io/v1alpha1`, OpenAPI v3 schema emission, and the `crdgen` binary writing [`deploy/crds/`](deploy/crds). Depends only on `kube`'s `derive` surface with no HTTP client, TLS stack, or controller runtime.
- [`crates/fwe-operator`](crates/fwe-operator): The `fwe-operator` CLI binary (`fwe-operator crds`, `fwe-operator render --serving <name> --from <dir>`, `fwe-operator servicemonitor`), the admin observability server library (`/metrics`, `/healthz`, `/readyz`; no subcommand binds it yet, it is started by the controller run loop once that lands, so the `ServiceMonitor` template has no target until then), and Kubernetes controller runtime boundary (`FweModel` verification `Job` scheduling with `(sizeBytes, mtimeUnix)` SHA-256 memoisation, `fwe inspect-gguf` / `fwe verify-store` parsing, and single-Job-per-node arbitration; `FweExpertPlacement` routing histogram ingestion, per-box `.set` `ConfigMap` publication, and advertised-set verification; `FweServing` `Deployment` / `Service` / remote-tier `ConfigMap` templates across `cuda`, `hip`, `level-zero`, and `cpu` plus the `reconcile_fweserving` rollout state machine — preflight arithmetic-order gates that fail a backend to `Failed` before any digest comparison, exactness-canary `Job` scheduling and verdict ingestion with sticky `Parked`/`Loading` canary status, `Soaking` spill-soak with restart/5xx health gating and `autoPromote`, manual-`kubectl-scale`-preserving `Deployment` replica ownership, orphaned-resource cleanup, router `backends.yaml` membership with Serving-first / Soaking-last ordering and a zero-write invariant for inactive servings, and `Ready` / `Failed` status conditions; `FweNode` NFD label snapshotting, sysfs/NVML/`fwe probe-node` capability parsing, and opt-in probe `Job` scheduling).
- [`deploy/monitoring`](deploy/monitoring): Golden Prometheus Operator [`servicemonitor.yaml`](deploy/monitoring/servicemonitor.yaml) template and Prometheus alert rules ([`alert-rules.yaml`](deploy/monitoring/alert-rules.yaml) + [`alert-rules.test.yaml`](deploy/monitoring/alert-rules.test.yaml), verified in CI with `promtool check rules` and `promtool test rules`).

## Regenerating CRDs

[`deploy/crds/`](deploy/crds) is committed and verified against the Rust types in `cargo test`. After changing any CRD schema or the single `with_fwe_api_group!` domain rule in `crates/fwe-operator-api/src/lib.rs`, regenerate the manifests with:

```sh
cargo run -p fwe-operator-api --bin crdgen
```

## Verification Gates

Every change must pass all five gates on both `amd64` and `arm64`:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --no-default-features --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release
```

## Licence

`fwe-operator` is licensed under the GNU Affero General Public License v3.0 only (`AGPL-3.0-only`); see [`LICENSE`](LICENSE). Combining `GPL-3.0-only` crates from `fwe-engine` (`fwe-core`, `fwe-formats`) into this `AGPL-3.0-only` network service is permitted under GPLv3 section 13.
