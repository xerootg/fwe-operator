//! `fwe-operator` command-line entry point.

use std::io::{self, Write as _};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use fwe_operator::controller::{
    DEFAULT_ADMIN_LISTEN, DEFAULT_OPERATOR_IMAGE, DEFAULT_RECONCILE_INTERVAL_SECS,
    DEFAULT_RUN_CANARY_ACTIVE_DEADLINE_SECS, OperatorRunConfig, run_controller_until,
};
use fwe_operator::observability::{
    DEFAULT_ADMIN_PORT_NAME, DEFAULT_OPERATOR_NAMESPACE, DEFAULT_SCRAPE_INTERVAL,
    DEFAULT_SCRAPE_TIMEOUT, DEFAULT_SERVICE_MONITOR_NAME, Dns1123Label, Dns1123Subdomain,
    IanaPortName, LabelPair, OperatorMetrics, ReadinessState, ScrapeDuration, ServiceMonitorConfig,
    render_service_monitor_yaml,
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
    /// Run the live reconciliation loop for all four controllers with the admin HTTP server.
    Run(RunArgs),
}

/// Flags of `fwe-operator run`, parsed straight into [`OperatorRunConfig`] fields.
#[derive(Debug, Args)]
struct RunArgs {
    /// Admin HTTP listener address serving `/metrics`, `/healthz`, and `/readyz`.
    #[arg(long, default_value = DEFAULT_ADMIN_LISTEN)]
    admin_listen: SocketAddr,
    /// Optional single namespace to watch; omit to watch all namespaces.
    #[arg(long)]
    namespace: Option<String>,
    /// Seconds between reconciliation passes (at least 1).
    #[arg(long, default_value_t = DEFAULT_RECONCILE_INTERVAL_SECS)]
    reconcile_interval_secs: u64,
    /// Container image providing `fwe inspect-gguf` / `fwe verify-store` for model verification Jobs.
    #[arg(long, default_value = DEFAULT_OPERATOR_IMAGE)]
    verify_image: String,
    /// Container image providing `fwe probe-node` for node probe Jobs.
    #[arg(long, default_value = DEFAULT_OPERATOR_IMAGE)]
    probe_image: String,
    /// Namespace in which node probe Jobs are created.
    #[arg(long, default_value = DEFAULT_OPERATOR_NAMESPACE)]
    probe_namespace: String,
    /// Optional dedicated canary container image; defaults to each backend's `image`.
    #[arg(long)]
    canary_image: Option<String>,
    /// Maximum runtime (`activeDeadlineSeconds`) for exactness canary Jobs.
    #[arg(long, default_value_t = DEFAULT_RUN_CANARY_ACTIVE_DEADLINE_SECS)]
    canary_deadline_secs: i64,
    /// Also verify models on nodes without an active serving or placement need.
    #[arg(long, default_value_t = false)]
    verify_parked_models: bool,
}

impl RunArgs {
    fn into_config(self) -> OperatorRunConfig {
        OperatorRunConfig {
            admin_listen: self.admin_listen,
            namespace: self.namespace,
            reconcile_interval: Duration::from_secs(self.reconcile_interval_secs),
            verify_image: self.verify_image,
            probe_image: self.probe_image,
            probe_namespace: self.probe_namespace,
            canary_image: self.canary_image,
            canary_active_deadline_secs: self.canary_deadline_secs,
            verify_parked_models: self.verify_parked_models,
        }
    }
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
        Command::Run(args) => {
            // Validate before connecting to Kubernetes so a bad flag fails fast with a clear message.
            let config = args.into_config();
            config.validate()?;

            let metrics = Arc::new(OperatorMetrics::new());
            let readiness = Arc::new(ReadinessState::default());
            let client = kube::Client::try_default().await?;

            let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
            #[cfg(unix)]
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
            tokio::spawn(async move {
                #[cfg(unix)]
                {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = sigterm.recv() => {}
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = tokio::signal::ctrl_c().await;
                }
                let _ = shutdown_tx.send(true);
                drop(shutdown_tx);
            });

            run_controller_until(client, config, metrics, readiness, shutdown_rx).await
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser;

    use fwe_operator::observability::{ServiceMonitorConfig, render_service_monitor_yaml};

    use super::{Cli, Command, OperatorRunConfig, ServiceMonitorArgs};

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

    #[test]
    fn run_subcommand_defaults_match_operator_run_config() -> Result<(), Box<dyn std::error::Error>>
    {
        let cli = Cli::try_parse_from(["fwe-operator", "run"])?;
        let Command::Run(args) = cli.command else {
            return Err("expected the run subcommand".into());
        };
        let config = args.into_config();
        assert_eq!(config, OperatorRunConfig::default());
        assert!(config.validate().is_ok(), "defaults must validate");
        Ok(())
    }

    #[test]
    fn run_subcommand_custom_flags_reach_the_config() -> Result<(), Box<dyn std::error::Error>> {
        let cli = Cli::try_parse_from([
            "fwe-operator",
            "run",
            "--admin-listen",
            "127.0.0.1:9443",
            "--namespace",
            "inference",
            "--reconcile-interval-secs",
            "5",
            "--verify-image",
            "ghcr.io/xerootg/fwe-engine:v1",
            "--probe-image",
            "ghcr.io/xerootg/fwe-engine:v2",
            "--probe-namespace",
            "ops",
            "--canary-image",
            "ghcr.io/xerootg/fwe-engine:canary",
            "--canary-deadline-secs",
            "900",
            "--verify-parked-models",
        ])?;
        let Command::Run(args) = cli.command else {
            return Err("expected the run subcommand".into());
        };
        let config = args.into_config();
        assert_eq!(config.admin_listen.to_string(), "127.0.0.1:9443");
        assert_eq!(config.namespace.as_deref(), Some("inference"));
        assert_eq!(config.reconcile_interval, std::time::Duration::from_secs(5));
        assert_eq!(config.verify_image, "ghcr.io/xerootg/fwe-engine:v1");
        assert_eq!(config.probe_image, "ghcr.io/xerootg/fwe-engine:v2");
        assert_eq!(config.probe_namespace, "ops");
        assert_eq!(
            config.canary_image.as_deref(),
            Some("ghcr.io/xerootg/fwe-engine:canary")
        );
        assert_eq!(config.canary_active_deadline_secs, 900);
        assert!(config.verify_parked_models);
        assert!(config.validate().is_ok());
        Ok(())
    }

    #[test]
    fn run_subcommand_rejects_invalid_flags_and_config_values()
    -> Result<(), Box<dyn std::error::Error>> {
        // Malformed values are rejected by clap's parser.
        for (flag, bad) in [
            ("--admin-listen", "not-an-address"),
            ("--reconcile-interval-secs", "abc"),
            ("--canary-deadline-secs", "1.5"),
        ] {
            assert!(
                Cli::try_parse_from(["fwe-operator", "run", flag, bad]).is_err(),
                "expected `{flag} {bad}` to be rejected"
            );
        }

        // Cross-field rules are rejected by OperatorRunConfig::validate.
        let zero_interval =
            Cli::try_parse_from(["fwe-operator", "run", "--reconcile-interval-secs", "0"])?;
        let Command::Run(args) = zero_interval.command else {
            return Err("expected the run subcommand".into());
        };
        let err = match args.into_config().validate() {
            Err(err) => err,
            Ok(()) => return Err("zero reconcile interval must be rejected".into()),
        };
        assert!(err.to_string().contains("reconcile interval"), "{err}");

        let blank_image = Cli::try_parse_from(["fwe-operator", "run", "--verify-image", "   "])?;
        let Command::Run(args) = blank_image.command else {
            return Err("expected the run subcommand".into());
        };
        assert!(args.into_config().validate().is_err());

        let bad_namespace =
            Cli::try_parse_from(["fwe-operator", "run", "--namespace", "Bad_Namespace"])?;
        let Command::Run(args) = bad_namespace.command else {
            return Err("expected the run subcommand".into());
        };
        let err = match args.into_config().validate() {
            Err(err) => err,
            Ok(()) => return Err("invalid namespace must be rejected".into()),
        };
        assert!(err.to_string().contains("Bad_Namespace"), "{err}");

        let bad_probe_namespace =
            Cli::try_parse_from(["fwe-operator", "run", "--probe-namespace", "Bad_Probe"])?;
        let Command::Run(args) = bad_probe_namespace.command else {
            return Err("expected the run subcommand".into());
        };
        let err = match args.into_config().validate() {
            Err(err) => err,
            Ok(()) => return Err("invalid probe namespace must be rejected".into()),
        };
        assert!(err.to_string().contains("Bad_Probe"), "{err}");

        let negative_deadline =
            Cli::try_parse_from(["fwe-operator", "run", "--canary-deadline-secs=-1"])?;
        let Command::Run(args) = negative_deadline.command else {
            return Err("expected the run subcommand".into());
        };
        assert!(args.into_config().validate().is_err());
        Ok(())
    }
}
