//! Writes generated CRD YAML manifests into `deploy/crds/`.

use std::env;

use fwe_operator_api::{ApiError, parse_crdgen_args, sync_crd_dir};

fn main() -> Result<(), ApiError> {
    let target = parse_crdgen_args(env::args_os().skip(1))?;
    let _written = sync_crd_dir(&target)?;
    Ok(())
}
