use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;
use indexmap::IndexMap;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    pub providers: Vec<ProviderConfig>,
    /// Routing rules, evaluated in order. The first rule that matches for a
    /// given request "wins" and decides the provider; a rule that doesn't
    /// match passes through to the next one. See [`RouterRule`].
    #[serde(default)]
    pub routers: Vec<RouterRule>,
    /// Plugins available to requests, keyed by plugin id (e.g.
    /// `[plugins.response-healing]`). See [`crate::plugins`].
    #[serde(default)]
    pub plugins: HashMap<String, PluginEntryConfig>,
    /// Classifiers run on every request before routing, keyed by classifier
    /// id (e.g. `[classifiers.keyword]`). See [`crate::classifiers`].
    #[serde(default)]
    pub classifiers: HashMap<String, ClassifierEntryConfig>,
    /// Classifiers run on every response after the provider replies, keyed
    /// by classifier id (e.g. `[response_classifiers.refusal]`). See
    /// [`crate::classifiers::ResponseClassifier`].
    #[serde(default)]
    pub response_classifiers: HashMap<String, ClassifierEntryConfig>,
}

/// Server-side configuration for one plugin or classifier: whether it's
/// enabled, plus arbitrary settings specific to that plugin/classifier.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct EntryConfig {
    pub enabled: bool,
    #[serde(flatten)]
    pub settings: serde_json::Map<String, serde_json::Value>,
}

/// Whether a plugin runs by default for every request, plus settings merged
/// with (and overridable by) a per-request `plugins` array entry of the same
/// id.
pub type PluginEntryConfig = EntryConfig;

/// Whether a classifier runs on every request, plus its settings (e.g. the
/// `keyword` classifier's tag/keyword lists).
pub type ClassifierEntryConfig = EntryConfig;

/// One entry of the `routers` chain. Each variant either resolves a request
/// to a provider, or "passes through" (returns no decision) so the next
/// rule in the chain gets a chance.
///
/// `providers` lists restrict which providers a rule considers; an empty
/// list (the default) means "every configured provider".
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RouterRule {
    /// Matches if the request's `model` starts with `model_prefix`, and
    /// routes to `provider`. If `rewrite_model` is set, it replaces `model`
    /// before forwarding.
    Prefix { model_prefix: String, provider: String, rewrite_model: Option<String> },
    /// Matches if `tag` is among the tags assigned by
    /// [`crate::classifiers`] (e.g. `"vision"`, `"nsfw"`, `"tools"`), and
    /// routes to `provider`. If `rewrite_model` is set, it replaces `model`
    /// before forwarding.
    Tag { tag: String, provider: String, rewrite_model: Option<String> },
    /// Picks the candidate with the lowest `cost_per_1m_tokens`. If
    /// `max_cost_per_1m_tokens` is set, candidates above it are excluded;
    /// if that leaves no candidates, this rule passes through.
    Price {
        #[serde(default)]
        providers: Vec<String>,
        max_cost_per_1m_tokens: Option<f64>,
    },
    /// Picks the candidate with the lowest `latency_ms`. Candidates that
    /// don't declare `latency_ms` are excluded. If `max_latency_ms` is set,
    /// candidates above it are also excluded; if that leaves no candidates,
    /// this rule passes through.
    Latency {
        #[serde(default)]
        providers: Vec<String>,
        max_latency_ms: Option<f64>,
    },
    /// Picks the candidate with the highest `throughput_tokens_per_sec`.
    /// Candidates that don't declare it are excluded. If
    /// `min_tokens_per_sec` is set, candidates below it are also excluded;
    /// if that leaves no candidates, this rule passes through.
    Throughput {
        #[serde(default)]
        providers: Vec<String>,
        min_tokens_per_sec: Option<f64>,
    },
    /// Always matches (assuming at least one candidate exists): ranks
    /// candidates by `score = quality_bias * quality - (1 - quality_bias) *
    /// cost_per_1m_tokens` and picks the highest. A sensible chain terminator.
    Fallback {
        #[serde(default)]
        providers: Vec<String>,
        #[serde(default = "default_quality_bias")]
        quality_bias: f64,
        /// If set, replaces the model name before forwarding (useful when the
        /// fallback provider requires a specific model name).
        rewrite_model: Option<String>,
    },
    /// Matches if `model` is one of the models `provider` reports having
    /// available, as discovered at startup via
    /// [`crate::router::ModelRouter::discover_models`] (currently only
    /// implemented for `ollama`-format providers, via `GET /api/tags`). If
    /// discovery hasn't run, failed, or didn't report `model`, this rule
    /// passes through.
    Discover { provider: String },
    /// Always matches: picks a provider at random from `providers` (or all
    /// configured providers if `providers` is empty). If `rewrite_model` is
    /// set, it replaces `model` before forwarding.
    ///
    /// If `candidates` is non-empty, picks a `{provider, model}` pair at
    /// random from that list instead, ignoring `providers`/`rewrite_model`.
    Random {
        #[serde(default)]
        providers: Vec<String>,
        rewrite_model: Option<String>,
        #[serde(default)]
        candidates: Vec<RandomCandidate>,
    },
    /// Routes to the model the `cev` classifier picked for this request
    /// (see [`crate::classifiers::cev`]). Passes through if it made no pick
    /// — it's disabled, or failed — or its confidence (0 = no idea, 1 =
    /// certain) is below `min_confidence`.
    Cev {
        #[serde(default)]
        min_confidence: f64,
    },
    /// Routes to the model the `llm` classifier picked for this request
    /// (see [`crate::classifiers::llm`]). Passes through if it made no pick
    /// — it's disabled, failed, timed out, or answered with something other
    /// than one of its `models`.
    Llm,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RandomCandidate {
    pub provider: String,
    pub model: String,
}

fn default_quality_bias() -> f64 {
    0.5
}

/// Records every request and response handled by the router as a line of
/// JSON, for debugging and auditing.
#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct LoggingConfig {
    pub enabled: bool,
    pub path: String,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        LoggingConfig { enabled: false, path: "logs/requests.jsonl".to_string() }
    }
}

/// OpenTelemetry export of traces, metrics, and logs over OTLP/HTTP. When
/// disabled (the default), no exporters are constructed and the router
/// behaves exactly as it would without this section present at all.
#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    pub enabled: bool,
    /// OTLP/HTTP endpoint, e.g. `"http://localhost:4318"`.
    pub otlp_endpoint: String,
    /// `service.name` resource attribute reported to the OTLP backend.
    pub service_name: String,
    /// Trace sampling ratio, 0.0-1.0. Applies to traces only — metrics and
    /// logs are always exported in full when enabled.
    pub sample_ratio: f64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        TelemetryConfig {
            enabled: false,
            otlp_endpoint: "http://localhost:4318".to_string(),
            service_name: "opensourcellmrouter".to_string(),
            sample_ratio: 1.0,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    /// Whether to serve the live request dashboard at `/dashboard` (and its
    /// `/dashboard/events` SSE feed).
    pub dashboard: bool,
    /// Env var holding a key clients may present (as `Authorization:
    /// Bearer <key>`, `x-api-key: <key>`, or `?api_key=<key>`) to reach any
    /// route other than `/health`. Read once at startup — see
    /// [`crate::auth::Auth`]. It goes by `"default"` in the request log.
    /// Omit it, `api_keys` and `kith` to leave the server unauthenticated
    /// (fine for `127.0.0.1`-only use; required reading if `host` is
    /// `0.0.0.0` or otherwise reachable off-box).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// More keys, one per client: `[server.api_keys]` maps a name, which the
    /// request log records for each request, to the env var holding that
    /// client's key, e.g. `laptop = "ROUTER_KEY_LAPTOP"`. Any of them (or
    /// `api_key_env`'s) gets in.
    pub api_keys: IndexMap<String, String>,
    /// Accept access tokens a kith hub signs for this router, in place of a
    /// key — see [`KithAuthConfig`].
    pub kith: Option<KithAuthConfig>,
    /// Lets the router start without `api_key_env` on a `host` other
    /// machines can reach, which it otherwise refuses to — for when
    /// something in front of it already controls who gets in (a reverse
    /// proxy that authenticates, or a container whose port is only
    /// published on the host's `127.0.0.1`). See [`Self::check_exposure`].
    pub allow_unauthenticated: bool,
    /// Host names an unauthenticated router answers to besides `localhost`,
    /// `*.localhost` and IP addresses, e.g. `["router.lan"]`. Requests
    /// addressed to any other name get `403`, which keeps web pages from
    /// reaching it through DNS rebinding. Ignored once a key or `kith` is
    /// configured.
    pub allowed_hosts: Vec<String>,
}

/// `[server.kith]`: let in callers holding an access token from a
/// [kith](https://github.com/CarterCole/kith) hub (spec §3.5) — an RFC 9068
/// JWT the hub signs for one audience and that lives 15 minutes, so one
/// copied out of a client's memory is soon worth nothing. Clients send it
/// where they'd send a key. See `docs/security.md`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KithAuthConfig {
    /// The hub's URL, as its tokens' `iss` names it, e.g. `https://hub.example`.
    pub issuer: String,
    /// This router's audience, e.g. `api://llm-router`: a token is accepted
    /// only if it was minted for this (`kith token --aud api://llm-router`).
    pub audience: String,
    /// Where the hub publishes its signing keys. Defaults to
    /// `<issuer>/.well-known/jwks.json`. Must be `https` unless it's on this
    /// machine.
    #[serde(default)]
    pub jwks_url: Option<String>,
    /// DIDs whose tokens are accepted, e.g. `["did:kith:…"]`; `["*"]`
    /// accepts anyone the hub signs for. Required: a hub that lets people
    /// sign up would otherwise let anyone in.
    pub subjects: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8090,
            dashboard: false,
            api_key_env: None,
            api_keys: IndexMap::new(),
            kith: None,
            allow_unauthenticated: false,
            allowed_hosts: Vec::new(),
        }
    }
}

impl ServerConfig {
    /// Fails if the router would accept connections from other machines
    /// without asking for a key or token (`authenticated` false), unless
    /// `allow_unauthenticated` says something else guards it: anyone who
    /// reached it could spend the providers' keys and read every request on
    /// the dashboard.
    pub fn check_exposure(&self, authenticated: bool) -> anyhow::Result<()> {
        if authenticated || self.allow_unauthenticated || is_loopback(&self.host) {
            return Ok(());
        }
        anyhow::bail!(
            "[server] host = \"{}\" accepts connections from other machines, but no api_key_env, \
             [server.api_keys] or [server.kith] is set, so anyone who can reach it could use your providers \
             and read every request. Set one (see docs/security.md), or host = \"127.0.0.1\" — or \
             allow_unauthenticated = true if something in front of the router already controls who reaches it",
            self.host
        )
    }
}

/// Whether `host` (an address to bind, or a URL's host) is this machine.
pub(crate) fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// The wire format a provider's API speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderFormat {
    OpenAi,
    Anthropic,
    /// Ollama's native API (`/api/chat`, `/api/tags`). `base_url` is
    /// Ollama's root, e.g. `http://localhost:11434` (no `/v1` suffix).
    Ollama,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProviderConfig {
    /// Name used to refer to this provider from `routers`.
    pub name: String,
    pub format: ProviderFormat,
    /// Base URL, e.g. `http://localhost:8080/v1` or `https://api.openai.com/v1`.
    pub base_url: String,
    /// Name of an environment variable holding the API key, if required.
    /// A provider whose key is unset is skipped entirely at startup.
    pub api_key_env: Option<String>,
    /// Blended cost in USD per 1M tokens. Used by `price` and `fallback` routers.
    #[serde(default)]
    pub cost_per_1m_tokens: f64,
    /// Subjective quality score (e.g. 0-100). Used by `fallback` routers.
    #[serde(default)]
    pub quality: f64,
    /// Typical response latency in milliseconds. Used by `latency` routers;
    /// providers that don't declare this are skipped by such rules.
    pub latency_ms: Option<f64>,
    /// Typical throughput in output tokens/sec. Used by `throughput`
    /// routers; providers that don't declare this are skipped by such rules.
    pub throughput_tokens_per_sec: Option<f64>,
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading config file {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing config file {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(host: &str) -> ServerConfig {
        ServerConfig { host: host.to_string(), ..Default::default() }
    }

    #[test]
    fn loopback_hosts_need_no_key() {
        for host in ["127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost", "LOCALHOST"] {
            assert!(server(host).check_exposure(false).is_ok(), "{host}");
        }
    }

    #[test]
    fn other_hosts_need_a_key() {
        for host in ["0.0.0.0", "::", "192.168.1.50", "router.lan"] {
            let err = server(host).check_exposure(false).unwrap_err().to_string();
            assert!(err.contains("api_key_env"), "{host}: {err}");
            assert!(server(host).check_exposure(true).is_ok(), "{host}");
        }
    }

    #[test]
    fn allow_unauthenticated_lets_other_hosts_start_without_a_key() {
        let config = ServerConfig { allow_unauthenticated: true, ..server("0.0.0.0") };
        assert!(config.check_exposure(false).is_ok());
    }

    #[test]
    fn named_keys_and_kith_parse_under_server() {
        let config: Config = toml::from_str(
            r#"
            providers = []

            [server]
            api_key_env = "ROUTER_API_KEY"

            [server.api_keys]
            laptop = "ROUTER_KEY_LAPTOP"
            ci     = "ROUTER_KEY_CI"

            [server.kith]
            issuer   = "https://hub.example"
            audience = "api://llm-router"
            subjects = ["did:kith:host"]
            "#,
        )
        .unwrap();

        let mut names: Vec<_> = config.server.api_keys.iter().map(|(n, v)| (n.as_str(), v.as_str())).collect();
        names.sort();
        assert_eq!(names, [("ci", "ROUTER_KEY_CI"), ("laptop", "ROUTER_KEY_LAPTOP")]);
        let kith = config.server.kith.unwrap();
        assert_eq!(kith.audience, "api://llm-router");
        assert_eq!(kith.jwks_url, None);
        assert_eq!(kith.subjects, ["did:kith:host"]);
    }

    #[test]
    fn a_misspelt_kith_setting_is_an_error() {
        let err = toml::from_str::<Config>(
            r#"
            providers = []
            [server.kith]
            issuer   = "https://hub.example"
            audience = "api://llm-router"
            subject  = ["did:kith:host"]
            "#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("subject"), "{err}");
    }
}
