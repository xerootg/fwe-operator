//! `fwe-operator` command-line entry point.

use std::io::{self, Write as _};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use fwe_operator::observability::{
    DEFAULT_ADMIN_PORT_NAME, DEFAULT_OPERATOR_NAMESPACE, DEFAULT_SCRAPE_INTERVAL,
    DEFAULT_SCRAPE_TIMEOUT, DEFAULT_SERVICE_MONITOR_NAME, Dns1123Label, Dns1123Subdomain,
    IanaPortName, LabelPair, ScrapeDuration, ServiceMonitorConfig, render_service_monitor_yaml,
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
    Servicemonitor(ServiceMonitorArgs),
}

/// Flags of `fwe-operator servicemonitor`, parsed straight into the typed config fields.
#[derive(Debug, Args)]
struct ServiceMonitorArgs {
    /// Target namespace for the `ServiceMonitor` and `fwe-operator` `Service`.
    #[arg(long, default_value = DEFAULT_OPERATOR_NAMESPACE)]
    namespace: Dns1123Label,
    /// Resource name for the `ServiceMonitor`.
    #[arg(long, default_value = DEFAULT_SERVICE_MONITOR_NAME)]
    name: Dns1123Subdomain,
    /// Named `Service` port exposing `/metrics`.
    #[arg(long, default_value = DEFAULT_ADMIN_PORT_NAME)]
    port: IanaPortName,
    /// Scrape interval duration (for example `30s`).
    #[arg(long, default_value = DEFAULT_SCRAPE_INTERVAL)]
    interval: ScrapeDuration,
    /// Per-scrape timeout duration (must be `<= --interval`).
    #[arg(long, default_value = DEFAULT_SCRAPE_TIMEOUT)]
    scrape_timeout: ScrapeDuration,
    /// Extra `key=value` label on the `ServiceMonitor` (repeatable), for example the label a
    /// Prometheus `serviceMonitorSelector` matches. If a key repeats, the last one wins. A
    /// label may replace the default metadata labels; scraping is unaffected because
    /// `spec.selector.matchLabels` keeps the defaults.
    #[arg(long = "label", value_name = "KEY=VALUE")]
    labels: Vec<LabelPair>,
}

impl ServiceMonitorArgs {
    fn into_config(self) -> ServiceMonitorConfig {
        ServiceMonitorConfig {
            name: self.name,
            namespace: self.namespace,
            port_name: self.port,
            interval: self.interval,
            scrape_timeout: self.scrape_timeout,
            extra_labels: self
                .labels
                .into_iter()
                .map(|pair| (pair.key, pair.value))
                .collect(),
            ..ServiceMonitorConfig::default()
        }
    }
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
        Command::Servicemonitor(args) => {
            let yaml = render_service_monitor_yaml(&args.into_config())?;
            io::stdout().write_all(yaml.as_bytes())?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser;

    use fwe_operator::observability::{ServiceMonitorConfig, render_service_monitor_yaml};

    use super::{Cli, Command, ServiceMonitorArgs};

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
            Command::Servicemonitor(ServiceMonitorArgs {
                namespace,
                interval,
                scrape_timeout,
                ..
            }) if namespace.as_str() == "monitoring"
                && interval.millis() == 15_000
                && scrape_timeout.as_str() == "5s"
        ));

        // Invalid values are rejected by clap's parser, before any manifest is built.
        for (flag, bad) in [
            ("--port", "9090"),
            ("--namespace", "Bad_Namespace"),
            ("--name", "Bad..Name"),
            ("--interval", "0s"),
            ("--interval", "5m"),
            ("--scrape-timeout", "15s15s"),
            ("--label", "release"),
            ("--label", "bad//key=v"),
            ("--label", "release=-bad"),
        ] {
            assert!(
                Cli::try_parse_from(["fwe-operator", "servicemonitor", flag, bad]).is_err(),
                "expected `{flag} {bad}` to be rejected"
            );
        }
        Ok(())
    }

    #[test]
    fn servicemonitor_label_flags_reach_the_rendered_metadata()
    -> Result<(), Box<dyn std::error::Error>> {
        let cli = Cli::try_parse_from([
            "fwe-operator",
            "servicemonitor",
            "--label",
            "release=kube-prometheus",
            "--label",
            "example.com/team=",
        ])?;
        let Command::Servicemonitor(args) = cli.command else {
            return Err("expected the servicemonitor subcommand".into());
        };
        let yaml = render_service_monitor_yaml(&args.into_config())?;
        assert!(yaml.contains("release: kube-prometheus"), "{yaml}");
        assert!(yaml.contains("example.com/team: \"\""), "{yaml}");
        Ok(())
    }

    #[test]
    fn servicemonitor_duplicate_and_colliding_labels_follow_the_documented_rules()
    -> Result<(), Box<dyn std::error::Error>> {
        let cli = Cli::try_parse_from([
            "fwe-operator",
            "servicemonitor",
            "--label",
            "release=first",
            "--label",
            "release=kube-prometheus",
            "--label",
            "app.kubernetes.io/name=override",
        ])?;
        let Command::Servicemonitor(args) = cli.command else {
            return Err("expected the servicemonitor subcommand".into());
        };
        let yaml = render_service_monitor_yaml(&args.into_config())?;
        // A repeated key: the last one wins.
        assert!(yaml.contains("release: kube-prometheus"), "{yaml}");
        assert!(!yaml.contains("release: first"), "{yaml}");
        // A label may replace a default metadata label...
        assert!(yaml.contains("app.kubernetes.io/name: override"), "{yaml}");
        // ...but scraping is unaffected: the selector keeps the default app label.
        assert!(
            yaml.contains("app.kubernetes.io/name: fwe-operator"),
            "{yaml}"
        );
        Ok(())
    }

    #[test]
    fn bare_servicemonitor_subcommand_renders_the_committed_golden_yaml()
    -> Result<(), Box<dyn std::error::Error>> {
        let cli = Cli::try_parse_from(["fwe-operator", "servicemonitor"])?;
        let Command::Servicemonitor(args) = cli.command else {
            return Err("expected the servicemonitor subcommand".into());
        };
        let cfg = args.into_config();
        assert_eq!(cfg, ServiceMonitorConfig::default());
        assert_eq!(
            render_service_monitor_yaml(&cfg)?,
            include_str!("../../../deploy/monitoring/servicemonitor.yaml")
        );
        Ok(())
    }
}
