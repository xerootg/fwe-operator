//! `fwe-operator` command-line entry point.

use std::io::{self, Write as _};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use fwe_operator::observability::{
    DEFAULT_ADMIN_PORT_NAME, DEFAULT_OPERATOR_NAMESPACE, DEFAULT_SCRAPE_INTERVAL,
    DEFAULT_SCRAPE_TIMEOUT, Dns1123Label, Dns1123Subdomain, IanaPortName, PromDuration,
    ServiceMonitorConfig, render_service_monitor_yaml,
};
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
    /// Render the Prometheus Operator `ServiceMonitor` manifest for `fwe-operator`'s `/metrics` admin endpoint.
    Servicemonitor {
        /// Target namespace for the `ServiceMonitor` and `fwe-operator` `Service`.
        #[arg(long, default_value = DEFAULT_OPERATOR_NAMESPACE)]
        namespace: Dns1123Label,
        /// Resource name for the `ServiceMonitor`.
        #[arg(long, default_value = "fwe-operator")]
        name: Dns1123Subdomain,
        /// Named `Service` port exposing `/metrics`.
        #[arg(long, default_value = DEFAULT_ADMIN_PORT_NAME)]
        port: IanaPortName,
        /// Scrape interval duration (for example `30s`).
        #[arg(long, default_value = DEFAULT_SCRAPE_INTERVAL)]
        interval: PromDuration,
        /// Per-scrape timeout duration (must be `<= --interval`).
        #[arg(long, default_value = DEFAULT_SCRAPE_TIMEOUT)]
        scrape_timeout: PromDuration,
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
        Command::Servicemonitor {
            namespace,
            name,
            port,
            interval,
            scrape_timeout,
        } => {
            let cfg = ServiceMonitorConfig {
                name,
                namespace,
                port_name: port,
                interval,
                scrape_timeout,
                ..ServiceMonitorConfig::default()
            };
            let yaml = render_service_monitor_yaml(&cfg)?;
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

        let sm = Cli::try_parse_from([
            "fwe-operator",
            "servicemonitor",
            "--namespace",
            "monitoring",
            "--interval",
            "15s",
            "--scrape-timeout",
            "5s",
        ])?;
        assert!(matches!(
            sm.command,
            Command::Servicemonitor {
                namespace,
                interval,
                scrape_timeout,
                ..
            } if namespace.as_str() == "monitoring"
                && interval.millis() == 15_000
                && scrape_timeout.as_str() == "5s"
        ));

        // Invalid values are rejected by clap's parser, before any manifest is built.
        for (flag, bad) in [
            ("--port", "9090"),
            ("--namespace", "Bad_Namespace"),
            ("--name", "Bad..Name"),
            ("--interval", "0s"),
            ("--scrape-timeout", "15s15s"),
        ] {
            assert!(
                Cli::try_parse_from(["fwe-operator", "servicemonitor", flag, bad]).is_err(),
                "expected `{flag} {bad}` to be rejected"
            );
        }
        Ok(())
    }
}
