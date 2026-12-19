# fwe-operator-api

Kubernetes Custom Resource Definition types (`FweModel`, `FweServing`, `FweExpertPlacement`, `FweNode`), OpenAPI v3 schema emission, and the `crdgen` binary for `fwe-operator`.

## Firewall and Licence

- Depends only on `kube`'s `derive` surface (`kube-core` + `kube-derive`), `k8s-openapi` (`v1_35`), `schemars`, `serde`, `serde_json`, `serde-saphyr`, and `thiserror`. It carries no HTTP client, TLS stack, CLI parser framework, or async controller runtime.
- `API_GROUP` (`fwe.xerootg.github.io`) and `API_VERSION` (`v1alpha1`) expand from the single `with_fwe_api_group!` rule in [`src/lib.rs`](src/lib.rs) so renaming the group is a one-line change plus `cargo run -p fwe-operator-api --bin crdgen`.
- Licensed under `AGPL-3.0-only` (see the workspace root [`LICENSE`](../../LICENSE)).
