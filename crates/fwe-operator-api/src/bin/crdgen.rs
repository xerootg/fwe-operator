//! Writes generated CRD YAML manifests into `deploy/crds/`.

use std::path::PathBuf;

use clap::Parser;
use fwe_operator_api::{ApiError, sync_crd_dir, workspace_crd_dir};

#[derive(Debug, Parser)]
#[command(name = "crdgen", about = "Generate fwe-operator CRD YAML manifests")]
struct Args {
    /// Target directory for generated `<plural>.yaml` CRD manifests.
    #[arg(long)]
    out_dir: Option<PathBuf>,
}

fn main() -> Result<(), ApiError> {
    let args = Args::parse();
    let target = args.out_dir.unwrap_or_else(workspace_crd_dir);
    let _written = sync_crd_dir(&target)?;
    Ok(())
}
