//! `fwe-operator` command-line entry point.

use std::io::{self, Write as _};

use clap::{Parser, Subcommand};
use fwe_operator::{OperatorError, bundled_crds_yaml};

#[derive(Debug, Parser)]
#[command(
    name = "fwe-operator",
    about = "Kubernetes operator for fwe-engine inference serving and placement"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Print all operator CustomResourceDefinition manifests as a YAML stream.
    Crds,
}

#[tokio::main]
async fn main() -> Result<(), OperatorError> {
    let cli = Cli::parse();
    match cli.command {
        Command::Crds => {
            let yaml = bundled_crds_yaml()?;
            io::stdout().write_all(yaml.as_bytes())?;
            Ok(())
        }
    }
}
