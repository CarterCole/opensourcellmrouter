mod auth;
mod canonical;
mod classifiers;
mod compliance;
mod config;
mod formats;
mod health;
mod kbm;
mod logging;
mod plugins;
mod propagation;
mod provider;
mod ratelimit;
mod router;
mod server;
mod speed;
mod spend;
mod stats;
mod tui;
mod upstream_status;
mod watch;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use anyhow::Context;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::WithExportConfig;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let config_path = match args.peek().map(String::as_str) {
        Some("watch") => {
            args.next();
            let url = args.next().unwrap_or_else(|| "http://localhost:8090".to_string());
            return watch::run(&url, viewer_client()?).await;
        }
        Some("tui") => {
            args.next();
            let url = args.next().unwrap_or_else(|| "http://localhost:8090".to_string());
            return tui::run(&url, viewer_client()?).await;
        }
        Some("--version" | "-V") => {
            println!("opensourcellmrouter {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("--help" | "-h") => {
            println!(
                "opensourcellmrouter {} — {}\n\n\
                 usage:\n  \
                 opensourcellmrouter [config.toml]   run the router (default ./config.toml)\n  \
                 opensourcellmrouter watch [url]     follow a running router's requests\n  \
                 opensourcellmrouter tui [url]       the same, as a terminal UI\n  \
                 opensourcellmrouter --version\n\n\
                 KEY=value lines in an `env` file next to the config are loaded into the\n\
                 environment (variables already set win). Docs: {}",
                env!("CARGO_PKG_VERSION"),
                env!("CARGO_PKG_DESCRIPTION"),
                env!("CARGO_PKG_HOMEPAGE"),
            );
            return Ok(());
        }
        _ => args.next().unwrap_or_else(|| "config.toml".to_string()),
    };

    load_env_file(&PathBuf::from(&config_path).with_file_name("env"))?;

    let config = config::Config::load(&PathBuf::from(&config_path))
        .with_context(|| format!("loading config from {config_path}"))?;

    let otel_state = init_telemetry(&config.telemetry)?;

    for warning in config.validate().context("validating config")? {
        tracing::warn!("{warning}");
    }

    let addr = format!("{}:{}", config.server.host, config.server.port);
    // The client-level read_timeout is a generous between-chunks inactivity
    // deadline (not an overall one), so it doesn't cut off long-lived
    // streaming responses. Non-streaming calls get an additional, tighter
    // deadline from `[server] request_timeout_secs` in `server::dispatch`.
    let client = reqwest::Client::builder()
        .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
        .read_timeout(UPSTREAM_READ_TIMEOUT)
        .build()
        .context("building the HTTP client")?;

    let mut model_router = router::ModelRouter::from_config(&config)?;
    model_router.discover_models(&client).await;
    let model_router = Arc::new(model_router);
    health::register_gauges(model_router.health().clone());
    ratelimit::register_gauges(model_router.clone());
    spawn_probes(model_router.clone(), client.clone());
    let upstream_status = Arc::new(upstream_status::UpstreamStatus::new(
        config
            .providers
            .iter()
            .filter(|p| model_router.provider(&p.name).is_some())
            .map(|p| (p.name.as_str(), p.format, p.base_url.as_str())),
        config.server.upstream_status_secs,
    ));
    upstream_status::register_gauges(upstream_status.clone(), &opentelemetry::global::meter("opensourcellmrouter"));
    upstream_status.spawn(client.clone());

    let logger = if config.logging.enabled {
        Some(Arc::new(
            logging::RequestLogger::new(&config.logging.path)
                .with_context(|| format!("opening log file {}", config.logging.path))?
                .with_bodies(config.logging.bodies),
        ))
    } else {
        None
    };

    let auth = auth::Auth::from_config(&config.server, |var| std::env::var(var).ok())?;
    config.server.check_exposure(auth.is_enabled())?;
    for line in auth.describe() {
        tracing::info!("{line}");
    }
    auth.prefetch().await;
    for (key, provider) in auth.limited_providers() {
        if !config.providers.iter().any(|p| p.name == provider) {
            anyhow::bail!("[server.api_keys] {key}: providers names '{provider}', which isn't a configured provider");
        }
        if model_router.provider(provider).is_none() {
            tracing::warn!(
                "[server.api_keys] {key} may use provider '{provider}', which is skipped (its key isn't set)"
            );
        }
    }
    let spend = spend::KeySpend::load(&config.server.key_spend_file)?;

    let enforcing = config.compliance.as_ref().is_some_and(|c| c.mode == compliance::Mode::Enforce);
    if enforcing && !auth.is_enabled() {
        anyhow::bail!(
            "[compliance] mode = \"enforce\" needs authentication: set [server] api_key_env, [server.api_keys] or [server.kith]"
        );
    }
    let compliance = match &config.compliance {
        Some(section) => {
            let base_dir = Path::new(&config_path).parent().unwrap_or_else(|| Path::new(""));
            let gate = compliance::Compliance::from_config(section, base_dir, |name| auth.can_produce(name))?;
            tracing::info!("compliance mode: {}", gate.mode().as_str());
            gate
        }
        None => compliance::Compliance::disabled(),
    };

    // The dashboard's cost and latency views start from the request log, so
    // they survive a restart. Read in the background: a long log shouldn't
    // hold up startup.
    let stats = Arc::new(stats::RequestStats::default());
    if config.logging.enabled {
        let started_ms = logging::LogEntry::now_ms();
        let (stats, router, path) = (stats.clone(), model_router.clone(), config.logging.path.clone());
        tokio::task::spawn_blocking(move || {
            let cost = |p: &str, m: &str, u: &canonical::Usage| router.request_cost(p, m, u);
            match stats.seed_from_log(Path::new(&path), started_ms, cost) {
                Ok(n) => tracing::info!("dashboard stats: read {n} recent requests from {path}"),
                Err(err) => tracing::warn!("dashboard stats: reading {path}: {err}"),
            }
        });
    }

    let plugin_registry = Arc::new(plugins::PluginRegistry::from_config(&config));
    let classifier_registry = Arc::new(classifiers::ClassifierRegistry::from_config(&config)?);
    let response_classifier_registry = Arc::new(classifiers::ResponseClassifierRegistry::from_config(&config));

    let (events, _) = tokio::sync::broadcast::channel(256);

    let decisions = if config.decisions.enabled {
        let key = std::env::var(&config.decisions.api_key_env).with_context(|| {
            format!(
                "[decisions] enabled = true with api_key_env = \"{}\", but that variable is not set",
                config.decisions.api_key_env
            )
        })?;
        Some(server::DecisionsProxy {
            base_url: config.decisions.base_url.trim_end_matches('/').to_string(),
            api_key: key,
        })
    } else {
        None
    };

    let app = server::build_app(
        server::AppState {
            router: model_router,
            client,
            logger,
            plugins: plugin_registry,
            classifiers: classifier_registry,
            response_classifiers: response_classifier_registry,
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(auth),
            spend: Arc::new(spend),
            allowed_hosts: config.server.allowed_hosts.clone(),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: match config.server.request_timeout_secs {
                0 => None,
                secs => Some(std::time::Duration::from_secs(secs)),
            },
            failover_attempts: config.server.failover_attempts,
            decisions,
            compliance: Arc::new(compliance),
            upstream_status,
            stats,
        },
        config.server.dashboard,
    );

    let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("binding to {addr}"))?;
    tracing::info!("opensourcellmrouter listening on {addr}");
    if otel_state.is_some() {
        // Stop gracefully so the batch exporters below get to flush. With
        // telemetry off there is nothing to flush, and shutdown behaves
        // exactly as before.
        serve_until_stopped(listener, app).await?;
    } else {
        axum::serve(listener, app).await?;
    }

    if let Some(otel_state) = otel_state {
        otel_state.tracer_provider.shutdown().context("shutting down OTel tracer provider")?;
        otel_state.meter_provider.shutdown().context("shutting down OTel meter provider")?;
        otel_state.logger_provider.shutdown().context("shutting down OTel logger provider")?;
    }

    Ok(())
}

/// How long requests in flight get to finish after SIGTERM or Ctrl-C before
/// the router flushes its telemetry and exits anyway. Open dashboard SSE
/// streams never finish on their own, so without a limit a graceful shutdown
/// would wait until systemd's SIGKILL and the flush would never run.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(10);

/// Serves until SIGTERM or Ctrl-C, then stops accepting connections and
/// gives requests in flight up to [`SHUTDOWN_DRAIN`] to finish. Used only
/// with telemetry on.
async fn serve_until_stopped(listener: tokio::net::TcpListener, app: axum::Router) -> anyhow::Result<()> {
    let stopping = Arc::new(tokio::sync::Notify::new());
    let signal = stopping.clone();
    let serve = axum::serve(listener, app).with_graceful_shutdown(async move {
        shutdown_signal().await;
        tracing::info!("shutting down: draining requests for up to {}s", SHUTDOWN_DRAIN.as_secs());
        signal.notify_one();
    });
    tokio::select! {
        served = serve => served?,
        () = async {
            stopping.notified().await;
            tokio::time::sleep(SHUTDOWN_DRAIN).await;
        } => tracing::warn!("shutting down: requests still open after {}s; closing them", SHUTDOWN_DRAIN.as_secs()),
    }
    Ok(())
}

/// Resolves on Ctrl-C, or on SIGTERM (what systemd sends) on Unix.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sigterm) => {
                sigterm.recv().await;
            }
            Err(err) => {
                tracing::warn!("can't listen for SIGTERM: {err}");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = term => {},
    }
}

/// How long to wait for a provider to accept a connection.
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a provider may go without sending a byte — before its response
/// starts, or between chunks of it — before the request fails. Generous,
/// since a model can think for minutes before a non-streamed answer, but
/// finite, so a provider that hangs doesn't hold a request open forever.
const UPSTREAM_READ_TIMEOUT: Duration = Duration::from_secs(600);

/// Env var the `watch` and `tui` commands read the router's API key from
/// (the value the server's `[server] api_key_env` names), if it has one.
const VIEWER_KEY_ENV: &str = "ROUTER_API_KEY";

/// The HTTP client `watch` and `tui` reach the router with: one that sends
/// `$ROUTER_API_KEY` as a bearer token, if that's set.
fn viewer_client() -> anyhow::Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(key) = std::env::var(VIEWER_KEY_ENV).ok().filter(|key| !key.is_empty()) {
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .with_context(|| format!("${VIEWER_KEY_ENV} isn't a valid header value"))?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    reqwest::Client::builder().default_headers(headers).build().context("building the HTTP client")
}

/// Probes every provider every `[health] probe_interval_secs` (see
/// [`provider::Provider::probe`] — no tokens spent), feeding the results to
/// the health registry and the `router.upstream.probes` counter. Does nothing
/// with an interval of 0.
fn spawn_probes(router: Arc<router::ModelRouter>, client: reqwest::Client) {
    let config = router.health().config().clone();
    if config.probe_interval_secs == 0 {
        return;
    }
    let interval = std::time::Duration::from_secs(config.probe_interval_secs);
    let timeout = std::time::Duration::from_secs(config.probe_timeout_secs.max(1));
    tokio::spawn(async move {
        let probes = opentelemetry::global::meter("opensourcellmrouter").u64_counter("router.upstream.probes").build();
        let mut ticker = tokio::time::interval(interval);
        loop {
            ticker.tick().await;
            let checks = router.providers().map(|p| async {
                let result = p.probe(&client, timeout).await;
                (p.name.clone(), result)
            });
            for (name, result) in futures_util::future::join_all(checks).await {
                let outcome = if result.is_ok() { "ok" } else { "fail" };
                probes.add(
                    1,
                    &[
                        opentelemetry::KeyValue::new("provider", name.clone()),
                        opentelemetry::KeyValue::new("result", outcome),
                    ],
                );
                router.health().record_probe(&name, result);
            }
        }
    });
}

/// Loads `KEY=value` lines from `path` (an `env` file beside the config) into
/// the environment, leaving variables that are already set alone. A missing
/// file is fine. This is how API keys reach a router started by launchd
/// (`brew services`), which can't source a file; systemd's `EnvironmentFile=`
/// reads the same format. Blank lines and `#` comments are skipped, and a
/// value may be wrapped in single or double quotes.
fn load_env_file(path: &std::path::Path) -> anyhow::Result<()> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err).with_context(|| format!("reading {}", path.display())),
    };
    for (key, value) in parse_env(&text) {
        if std::env::var_os(&key).is_none() {
            // SAFETY: called at the top of `main`, before the router spawns
            // any task or thread that reads the environment.
            unsafe { std::env::set_var(&key, value) };
        }
    }
    Ok(())
}

fn parse_env(text: &str) -> Vec<(String, String)> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let l = l.strip_prefix("export ").unwrap_or(l);
            let (k, v) = l.split_once('=')?;
            let v = v.trim();
            let v = v
                .strip_prefix('"')
                .and_then(|v| v.strip_suffix('"'))
                .or_else(|| v.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                .unwrap_or(v);
            Some((k.trim().to_string(), v.to_string()))
        })
        .filter(|(k, _)| !k.is_empty())
        .collect()
}

/// Handles to the OTel providers, kept alive for the lifetime of `main` so
/// their batch exporters can flush on shutdown.
struct OtelState {
    tracer_provider: opentelemetry_sdk::trace::SdkTracerProvider,
    meter_provider: opentelemetry_sdk::metrics::SdkMeterProvider,
    logger_provider: opentelemetry_sdk::logs::SdkLoggerProvider,
}

/// The OTLP/HTTP URL for one signal (`traces`, `metrics` or `logs`) under the
/// configured base endpoint. opentelemetry-otlp uses an endpoint passed to
/// `with_endpoint` exactly as given — it only appends `/v1/<signal>` to the
/// `OTEL_EXPORTER_OTLP_ENDPOINT` env var — so without this every signal
/// would be POSTed to the collector's root and dropped.
fn otlp_signal_url(base: &str, signal: &str) -> String {
    let base = base.trim_end_matches('/');
    let suffix = format!("/v1/{signal}");
    if base.ends_with(&suffix) { base.to_string() } else { format!("{base}{suffix}") }
}

/// Initializes the global `tracing` subscriber. When `telemetry.enabled` is
/// true, composes the plain stdout `fmt` layer with OTLP-exporting trace,
/// metric, and log layers; otherwise the subscriber behaves exactly as it
/// did before telemetry support existed.
fn init_telemetry(telemetry: &config::TelemetryConfig) -> anyhow::Result<Option<OtelState>> {
    propagation::set_enabled(telemetry.enabled);
    if !telemetry.enabled {
        tracing_subscriber::registry()
            .with(tracing_subscriber::EnvFilter::from_default_env())
            .with(tracing_subscriber::fmt::layer())
            .init();
        return Ok(None);
    }

    let resource = opentelemetry_sdk::Resource::builder().with_service_name(telemetry.service_name.clone()).build();

    let span_exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_endpoint(otlp_signal_url(&telemetry.otlp_endpoint, "traces"))
        .build()
        .context("building OTLP span exporter")?;
    let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_batch_exporter(span_exporter)
        .with_resource(resource.clone())
        // A caller's sampling decision wins (it arrives in `traceparent`, see
        // `crate::propagation`), so a trace sampled upstream isn't cut at
        // the router; `sample_ratio` decides only for traces that start here.
        .with_sampler(opentelemetry_sdk::trace::Sampler::ParentBased(Box::new(
            opentelemetry_sdk::trace::Sampler::TraceIdRatioBased(telemetry.sample_ratio),
        )))
        .build();
    opentelemetry::global::set_text_map_propagator(opentelemetry_sdk::propagation::TraceContextPropagator::new());
    let tracer = tracer_provider.tracer("opensourcellmrouter");

    let metric_exporter = opentelemetry_otlp::MetricExporter::builder()
        .with_http()
        .with_endpoint(otlp_signal_url(&telemetry.otlp_endpoint, "metrics"))
        .build()
        .context("building OTLP metric exporter")?;
    let meter_provider = opentelemetry_sdk::metrics::SdkMeterProvider::builder()
        .with_periodic_exporter(metric_exporter)
        .with_resource(resource.clone())
        .build();
    opentelemetry::global::set_meter_provider(meter_provider.clone());

    let log_exporter = opentelemetry_otlp::LogExporter::builder()
        .with_http()
        .with_endpoint(otlp_signal_url(&telemetry.otlp_endpoint, "logs"))
        .build()
        .context("building OTLP log exporter")?;
    let logger_provider = opentelemetry_sdk::logs::SdkLoggerProvider::builder()
        .with_batch_exporter(log_exporter)
        .with_resource(resource)
        .build();
    let log_bridge = opentelemetry_appender_tracing::layer::OpenTelemetryTracingBridge::new(&logger_provider);

    tracing_subscriber::registry()
        .with(tracing_subscriber::EnvFilter::from_default_env())
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_opentelemetry::layer().with_tracer(tracer))
        .with(log_bridge)
        .init();

    Ok(Some(OtelState { tracer_provider, meter_provider, logger_provider }))
}

#[cfg(test)]
mod otlp_tests {
    #[test]
    fn parses_env_files() {
        let parsed = super::parse_env("# keys\nA=1\nexport B = \"two words\"\nC='x=y'\n\nbad line\n=nokey\n");
        assert_eq!(
            parsed,
            vec![("A".into(), "1".into()), ("B".into(), "two words".into()), ("C".into(), "x=y".into())]
        );
    }

    #[test]
    fn otlp_signal_url_appends_the_signal_path() {
        assert_eq!(super::otlp_signal_url("http://localhost:4318", "metrics"), "http://localhost:4318/v1/metrics");
        assert_eq!(super::otlp_signal_url("http://c:4318/", "traces"), "http://c:4318/v1/traces");
        assert_eq!(super::otlp_signal_url("http://c:4318/v1/logs", "logs"), "http://c:4318/v1/logs");
    }
}
