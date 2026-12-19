# fwe-operator (binary and controllers)

Kubernetes controller binary, child resource templates, and offline `render` / `crds` commands for `fwe-operator`.

## Firewall and Licence

- This is the only crate in the workspace permitted to depend on `kube`'s HTTP client, TLS stack, and `kube-runtime`, or to perform network I/O.
- Licensed under `AGPL-3.0-only` (see the workspace root [`LICENSE`](../../LICENSE)).
