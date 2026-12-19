# fwe-operator (binary)

CLI binary (`fwe-operator crds`) and Kubernetes operator runtime boundary for `fwe-operator`, including `FweNode` NFD label snapshotting, DRM sysfs / NVML / `fwe probe-node` capability report parsing (`amdgpu`, `xe`, `nvidia`), and opt-in daily node probe `Job` scheduling.

## Firewall and Licence

- This is the only crate in the workspace permitted to depend on `kube`'s HTTP client, TLS stack, and `kube-runtime`, or to perform network I/O.
- Licensed under `AGPL-3.0-only` (see the workspace root [`LICENSE`](../../LICENSE)).
