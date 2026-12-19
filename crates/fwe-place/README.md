# fwe-place

Pure routed-expert placement planner (`f53place` port) and `.set` / `.idx` / `plan.json` encoder for `fwe-operator`.

## Firewall and Licence

- Depends only on `fwe-core` (pinned to `xerootg/fwe-engine` `main` for `fwe_core::expert_bank` slot sizing), `serde`, `serde_json`, and `thiserror`.
- Zero Kubernetes, HTTP, async runtime, or filesystem I/O dependencies; all inputs are `&[u8]` GGUF headers, `&str` K3XS sidecar JSON, `&str` routing CSVs, and validated configuration structs.
- Licensed under `AGPL-3.0-only` (see the workspace root [`LICENSE`](../../LICENSE)). Linking `GPL-3.0-only` `fwe-core` into this `AGPL-3.0-only` workspace is permitted under GPLv3 section 13.
