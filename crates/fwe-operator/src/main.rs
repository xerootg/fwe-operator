//! `fwe-operator` command-line entry point.

use std::io::{self, Write as _};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use fwe_operator::serving::render_serving_from_path;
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
    /// Render the Kubernetes manifests (`ConfigMap`, `Service`, `Deployment`) for an `FweServing` from local YAML files.
    Render {
        /// Name of the `FweServing` resource to render.
        #[arg(long)]
        serving: String,
        /// Directory (or YAML file) holding `FweServing`, `FweModel`, and optional `FweExpertPlacement` / `FweNode` manifests.
        #[arg(long)]
        from: PathBuf,
        /// Optional namespace disambiguator when `--from` contains multiple namespaces.
        #[arg(long)]
        namespace: Option<String>,
    },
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
        Command::Render {
            serving,
            from,
            namespace,
        } => {
            let yaml = render_serving_from_path(&from, &serving, namespace.as_deref())?;
            io::stdout().write_all(yaml.as_bytes())?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser;

    use super::{Cli, Command};

    #[test]
    fn cli_parses_crds_and_render_subcommands() -> Result<(), clap::Error> {
        let crds = Cli::try_parse_from(["fwe-operator", "crds"])?;
        assert!(matches!(crds.command, Command::Crds));

        let render = Cli::try_parse_from([
            "fwe-operator",
            "render",
            "--serving",
            "glm-flash",
            "--from",
            "configs/inference",
            "--namespace",
            "inference",
        ])?;
        assert!(matches!(
            render.command,
            Command::Render {
                serving,
                from,
                namespace,
            } if serving == "glm-flash"
                && from == Path::new("configs/inference")
                && namespace.as_deref() == Some("inference")
        ));
        Ok(())
    }
}
