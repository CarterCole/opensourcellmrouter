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
    /// Upstream health tracking: passive circuit breaking and token-free
    /// active probes. See [`HealthConfig`] and `docs/health.md`.
    #[serde(default)]
    pub health: HealthConfig,
    /// Who may call the router, and the log of every decision. Absent means no
    /// gate at all. See [`crate::compliance`].
    pub compliance: Option<crate::compliance::ComplianceConfig>,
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
    /// Extra capability tags to attach to specific models by id, merged with
    /// the ones discovered from the provider (e.g. `"tools"` derived from
    /// `supported_parameters`). Use for labels the provider doesn't report,
    /// such as `"uncensored"`. Example:
    /// `[model_capabilities]` then `"author/model:free" = ["uncensored", "tools"]`.
    /// Tags surface in `GET /v1/models` and participate in capability-based
    /// routing (`tag` rules and `needed_capabilities` filtering).
    #[serde(default)]
    pub model_capabilities: HashMap<String, Vec<String>>,
    /// Facts about specific models, keyed by model id (`[models."<id>"]`),
    /// for `GET /v1/models.jsonld`: family, context window and modalities a
    /// provider doesn't report, or reports wrong. Each one set here wins over
    /// what discovery found. See [`ModelFacts`] and `docs/models.md`.
    #[serde(default)]
    pub models: HashMap<String, ModelFacts>,
    /// Google Gemini **Decisions API** passthrough (`POST /v1/decisions`).
    /// Disabled by default; see [`DecisionsConfig`].
    #[serde(default)]
    pub decisions: DecisionsConfig,
}

/// One `[models."<id>"]` entry: what the router says about a model in
/// `GET /v1/models.jsonld`, over what its provider reported.
///
/// ```toml
/// [models."claude-opus-5-5"]
/// family = "claude"
/// context_window = 200000
/// input_modalities = ["text", "image"]
/// output_modalities = ["text"]
/// ```
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFacts {
    /// The family (class of models) it belongs to, e.g. `"claude"`.
    pub family: Option<String>,
    /// Its context window, in the vendor's tokens.
    pub context_window: Option<u64>,
    /// What it accepts.
    pub input_modalities: Option<Vec<crate::kbm::Modality>>,
    /// What it produces; empty for an embedding model.
    pub output_modalities: Option<Vec<crate::kbm::Modality>>,
}

/// Configuration for the `POST /v1/decisions` endpoint, which forwards a
/// request body verbatim to Google's Gemini Decisions API
/// (`{base_url}/decisions`, authenticated with `x-goog-api-key`). The
/// Decisions API is not OpenAI-compatible and lives on a different base path
/// and auth than a `format = "openai"` Gemini provider, so it is wired
/// separately rather than through the `providers`/`routers` pipeline. The
/// client never supplies the Google key — it is read from `api_key_env` at
/// startup and injected server-side.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DecisionsConfig {
    /// Whether to serve `POST /v1/decisions`. Off by default.
    pub enabled: bool,
    /// Gemini root including the API version, no `/decisions` suffix.
    pub base_url: String,
    /// Env var holding the Gemini API key. Resolved once at startup; the
    /// router fails to start if `enabled` and this is unset.
    pub api_key_env: String,
}

impl Default for DecisionsConfig {
    fn default() -> Self {
        DecisionsConfig {
            enabled: false,
            base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
            api_key_env: "GEMINI_API_KEY".to_string(),
        }
    }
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
    /// [`crate::router::ModelRouter::discover_models`] (implemented for
    /// `ollama`-format providers via `GET /api/tags`, and `openai`- and
    /// `anthropic`-format providers via `GET {base_url}/models`). If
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
        /// Weight the pick by each candidate's measured health: success rate
        /// over the square root of its average latency (see
        /// [`crate::health::HealthRegistry::weight`]). Off: a uniform pick.
        #[serde(default)]
        weighted: bool,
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
    /// Whether each line keeps the prompt and the reply: `system`,
    /// `messages` and the response's text and tool calls. `false` keeps
    /// everything else (who, which model, timing, tags, usage, errors,
    /// `trace_id`), for a log that is shipped somewhere else, such as a
    /// log store. The dashboard feed is unaffected.
    pub bodies: bool,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        LoggingConfig { enabled: false, path: "logs/requests.jsonl".to_string(), bodies: true }
    }
}

/// Upstream health tracking (`[health]`). Every upstream — a provider plus
/// a model — gets a circuit breaker fed by real traffic: `failure_threshold`
/// failures in a row eject it for `base_cooldown_secs`, doubling on each
/// re-ejection up to `max_cooldown_secs`. Errors that won't fix themselves
/// (403, 404, 410) eject for `max_cooldown_secs` straight away, and a
/// connection failure or 401 ejects the whole provider. After its cooldown an
/// upstream gets one trial request; success restores it. Routing skips
/// ejected upstreams, unless every candidate is ejected.
///
/// Active probes (`probe_interval_secs`, `0` = off) check each provider with
/// a request that costs no tokens — its model list, or ComfyUI's
/// `/system_stats` — and eject it while unreachable or answering 5xx.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct HealthConfig {
    /// Off: routing ignores health (it's still measured and reported).
    pub enabled: bool,
    pub failure_threshold: u32,
    pub base_cooldown_secs: u64,
    pub max_cooldown_secs: u64,
    pub probe_interval_secs: u64,
    pub probe_timeout_secs: u64,
}

impl Default for HealthConfig {
    fn default() -> Self {
        HealthConfig {
            enabled: true,
            failure_threshold: 3,
            base_cooldown_secs: 30,
            max_cooldown_secs: 600,
            probe_interval_secs: 30,
            probe_timeout_secs: 5,
        }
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
    /// client's key, e.g. `laptop = "ROUTER_KEY_LAPTOP"`, or to a table that
    /// also limits what the key may do (see [`KeyLimits`]). Any of them (or
    /// `api_key_env`'s) gets in.
    pub api_keys: IndexMap<String, ApiKeyEntry>,
    /// Where each key's running spend is kept, in total and per UTC day, so
    /// `budget_usd` and `daily_budget_usd` hold across restarts. A relative
    /// path resolves against the working directory.
    pub key_spend_file: String,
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
    /// Seconds to wait for a non-streaming upstream call before giving up
    /// with a 502. `0` disables the deadline. Streaming requests are exempt
    /// (they're bounded by the 10s connect timeout plus the client's own
    /// patience, since deltas flow as they arrive).
    pub request_timeout_secs: u64,
    /// After an upstream call fails, how many times to re-route the request
    /// to a different provider (each attempt excludes every provider that
    /// already failed). `0` (the default) preserves fail-fast behavior.
    /// Streaming requests only fail over before the first byte is sent.
    pub failover_attempts: u32,
    /// Seconds between polls of an upstream that serves
    /// `/.well-known/llm-upstream-status` (its queue, resident model and
    /// swap schedule — see [`crate::upstream_status`]). `0` turns discovery
    /// and polling off. Default 2.
    pub upstream_status_secs: u64,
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
    /// Also accept session tokens (kith spec §3.3) that a listed subject's
    /// own device signs, with no hub token: a device grant certifies a
    /// session key, which signs a token for this router's audience that
    /// lives at most 5 minutes and is used once. The DID's key event log is
    /// fetched from `kel_url` and replayed here, so the device must be one
    /// the DID's log says is active. Needs `subjects` to list DIDs (not
    /// `"*"`). For agents and small devices that can't reach the hub.
    #[serde(default)]
    pub sessions: bool,
    /// Where a DID's key event log is fetched, with `{did}` in it. Defaults
    /// to `<issuer>/v1/kel/{did}`. Must be `https` unless it's on this
    /// machine.
    #[serde(default)]
    pub kel_url: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 8090,
            dashboard: false,
            api_key_env: None,
            api_keys: IndexMap::new(),
            key_spend_file: "key-spend.json".to_string(),
            kith: None,
            allow_unauthenticated: false,
            allowed_hosts: Vec::new(),
            request_timeout_secs: 300,
            failover_attempts: 2,
            upstream_status_secs: 2,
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

/// One `[server.api_keys]` entry: the env var holding the key, or a table
/// that also limits the key, e.g.
/// `livetranslate = { env = "ROUTER_KEY_LT", providers = ["anthropic"], models = ["claude-"], budget_usd = 5.0, daily_budget_usd = 1.0 }`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ApiKeyEntry {
    Env(String),
    Limited(KeyLimits),
}

impl ApiKeyEntry {
    pub fn limits(&self) -> KeyLimits {
        match self {
            ApiKeyEntry::Env(var) => KeyLimits { env: var.clone(), ..KeyLimits::default() },
            ApiKeyEntry::Limited(limits) => limits.clone(),
        }
    }
}

/// What one API key may do. Every limit is optional; a key with none of
/// them behaves exactly like a plain `name = "ENV_VAR"` key.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct KeyLimits {
    /// Env var holding the key. Read once at startup; the router won't
    /// start if it's unset or empty.
    pub env: String,
    /// Requests per minute this key may make. Omit for no limit.
    #[serde(default)]
    pub requests_per_min: Option<u32>,
    /// Providers this key's requests may go to. With exactly one, every
    /// request goes there with its model unchanged, skipping `routers`;
    /// with several, `routers` only picks among them.
    #[serde(default)]
    pub providers: Vec<String>,
    /// Model name prefixes this key may ask for, e.g. `["claude-"]`.
    #[serde(default)]
    pub models: Vec<String>,
    /// Dollars this key may spend in total, priced from each provider's
    /// `pricing_file` (or `cost_per_1m_tokens`) and kept in
    /// `[server] key_spend_file`. Once spent, its requests get `402`.
    #[serde(default)]
    pub budget_usd: Option<f64>,
    /// Dollars this key may spend per UTC day (midnight to midnight UTC),
    /// priced and kept like `budget_usd`. Once today's is spent, its
    /// requests get `429` with `Retry-After` until 00:00 UTC.
    #[serde(default)]
    pub daily_budget_usd: Option<f64>,
}

impl KeyLimits {
    /// Whether this key is limited in what it may reach. A limited key only
    /// gets the chat endpoints: the passthrough endpoints (embeddings,
    /// images, audio) and the dashboard bypass these limits.
    pub fn is_limited(&self) -> bool {
        !self.providers.is_empty()
            || !self.models.is_empty()
            || self.budget_usd.is_some()
            || self.daily_budget_usd.is_some()
    }

    /// Whether this key may ask for `model`.
    pub fn allows_model(&self, model: &str) -> bool {
        self.models.is_empty() || self.models.iter().any(|prefix| model.starts_with(prefix.as_str()))
    }

    /// Whether this key's requests may go to `provider`.
    pub fn allows_provider(&self, provider: &str) -> bool {
        self.providers.is_empty() || self.providers.iter().any(|p| p == provider)
    }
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
    /// Google's Gemini **native** API (`{base_url}/models/{model}:generateContent`,
    /// `:streamGenerateContent`, `GET {base_url}/models`). `base_url` is the
    /// Gemini root including the version, e.g.
    /// `https://generativelanguage.googleapis.com/v1beta` (no `/openai`
    /// suffix). Auth is the `x-goog-api-key` header. See `formats::google`.
    Google,
    /// A local/remote **ComfyUI** server, used for image generation only
    /// (`POST /v1/images`). `base_url` is the ComfyUI root, e.g.
    /// `http://100.x.y.z:8188`. Chat/embeddings are unsupported. The provider
    /// submits a default txt2img graph built from its `[providers.comfy]`
    /// settings, polls `/history`, and returns the rendered image. See
    /// `formats::comfy`.
    Comfy,
}

/// Settings for a `format = "comfy"` provider (`[providers.comfy]`): which
/// model ids it answers to, the checkpoint to load, and default sampler
/// parameters for the built-in txt2img graph. Required when `format = "comfy"`.
#[derive(Debug, Clone, Deserialize)]
pub struct ComfyConfig {
    /// Model ids clients pass as `"model"` to reach this ComfyUI server; each
    /// renders with the same `checkpoint` and defaults below.
    pub models: Vec<String>,
    /// Checkpoint filename exactly as it appears in ComfyUI's
    /// `CheckpointLoaderSimple` (e.g. `"sd_xl_base_1.0.safetensors"`).
    pub checkpoint: String,
    #[serde(default = "comfy_default_steps")]
    pub steps: u32,
    #[serde(default = "comfy_default_cfg")]
    pub cfg: f32,
    #[serde(default = "comfy_default_sampler")]
    pub sampler: String,
    #[serde(default = "comfy_default_scheduler")]
    pub scheduler: String,
    #[serde(default = "comfy_default_dim")]
    pub width: u32,
    #[serde(default = "comfy_default_dim")]
    pub height: u32,
    /// Negative prompt applied to every render.
    #[serde(default)]
    pub negative_prompt: String,
    /// Seconds to wait for a render before giving up.
    #[serde(default = "comfy_default_timeout")]
    pub timeout_secs: u64,
}

fn comfy_default_steps() -> u32 {
    20
}
fn comfy_default_cfg() -> f32 {
    7.0
}
fn comfy_default_sampler() -> String {
    "euler".to_string()
}
fn comfy_default_scheduler() -> String {
    "normal".to_string()
}
fn comfy_default_dim() -> u32 {
    1024
}
fn comfy_default_timeout() -> u64 {
    180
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
    /// JSON file of per-model prices for this provider, in the format
    /// `scripts/fetch_anthropic_prices.py` writes. Read at startup; a model
    /// listed there is scored by `price` and `fallback` rules with its own
    /// prices instead of `cost_per_1m_tokens`. A relative path resolves
    /// against the working directory.
    #[serde(default)]
    pub pricing_file: Option<String>,
    /// ComfyUI settings; required when `format = "comfy"`, ignored otherwise.
    /// Table form: `[providers.comfy]`. See [`ComfyConfig`].
    #[serde(default)]
    pub comfy: Option<ComfyConfig>,
    /// The provider's rate limits, enforced by routing around it once a
    /// budget is spent. Table form: `[providers.rate_limit]`. See
    /// [`RateLimitConfig`] and `docs/health.md`. Limits the provider reports
    /// in response headers are followed whether or not this is set.
    #[serde(default)]
    pub rate_limit: RateLimitConfig,
}

/// Budgets for one provider (`[providers.rate_limit]`). Minute windows are
/// rolling; day windows are UTC days. Unset fields aren't limited.
#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct RateLimitConfig {
    pub requests_per_minute: Option<u32>,
    pub requests_per_day: Option<u32>,
    /// Input plus output tokens.
    pub tokens_per_minute: Option<u64>,
    pub tokens_per_day: Option<u64>,
    /// A daily budget of provider-defined units, summed from the
    /// `units_header` of each reply — e.g. Cloudflare's 10,000 free neurons
    /// a day, from `cf-ai-neurons`.
    pub units_per_day: Option<f64>,
    pub units_header: Option<String>,
    /// Budgets apply to each model separately, not the provider as a whole.
    pub per_model: bool,
}

impl RateLimitConfig {
    /// Whether any budget is configured.
    pub fn is_set(&self) -> bool {
        self.requests_per_minute.is_some()
            || self.requests_per_day.is_some()
            || self.tokens_per_minute.is_some()
            || self.tokens_per_day.is_some()
            || self.units_per_day.is_some()
    }
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading config file {}", path.display()))?;
        let mut config: Config =
            toml::from_str(&text).with_context(|| format!("parsing config file {}", path.display()))?;
        config.resolve_pricing_files(path);
        Ok(config)
    }

    /// A relative `pricing_file` that isn't in the working directory is
    /// looked for next to the config file, then in the install's
    /// `share/opensourcellmrouter/` (`/usr/share/...` for the .deb, the
    /// formula's `pkgshare` for Homebrew), so one config works from a
    /// checkout and from a package. Left as written if none has it (the
    /// router then reports it missing).
    fn resolve_pricing_files(&mut self, config_path: &Path) {
        let config_dir = config_path.parent().map(Path::to_path_buf);
        let share_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent()?.parent().map(|prefix| prefix.join("share/opensourcellmrouter")));
        for provider in &mut self.providers {
            let Some(file) = &provider.pricing_file else { continue };
            let file_path = Path::new(file);
            if file_path.is_absolute() || file_path.exists() {
                continue;
            }
            if let Some(found) =
                [&config_dir, &share_dir].into_iter().flatten().map(|dir| dir.join(file_path)).find(|p| p.exists())
            {
                provider.pricing_file = Some(found.to_string_lossy().into_owned());
            }
        }
    }

    /// Semantic checks beyond what deserialization enforces, so mistakes
    /// like a router rule naming a provider that doesn't exist fail at
    /// startup instead of surfacing as a per-request routing miss. Hard
    /// misconfigurations return `Err`; advisory findings come back as
    /// warning strings for the caller to log (config is loaded before the
    /// tracing subscriber exists, so this can't log them itself).
    pub fn validate(&self) -> anyhow::Result<Vec<String>> {
        let mut names = std::collections::HashSet::new();
        for provider in &self.providers {
            if !names.insert(provider.name.as_str()) {
                anyhow::bail!("duplicate provider name '{}' in [providers]", provider.name);
            }
            if provider.format == ProviderFormat::Comfy && provider.comfy.is_none() {
                anyhow::bail!(
                    "provider '{}' has format = \"comfy\" but no [providers.comfy] settings (checkpoint, models)",
                    provider.name
                );
            }
        }

        let check = |index: usize, rule_type: &str, provider: &str| -> anyhow::Result<()> {
            if names.contains(provider) {
                Ok(())
            } else {
                anyhow::bail!("[[routers]] entry {index} ({rule_type}) references unknown provider '{provider}'")
            }
        };

        for (i, rule) in self.routers.iter().enumerate() {
            match rule {
                RouterRule::Prefix { provider, .. } => check(i, "prefix", provider)?,
                RouterRule::Tag { provider, .. } => check(i, "tag", provider)?,
                RouterRule::Discover { provider } => check(i, "discover", provider)?,
                RouterRule::Price { providers, .. }
                | RouterRule::Latency { providers, .. }
                | RouterRule::Throughput { providers, .. }
                | RouterRule::Fallback { providers, .. } => {
                    for p in providers {
                        check(i, "candidate list", p)?;
                    }
                }
                RouterRule::Random { providers, candidates, .. } => {
                    for p in providers {
                        check(i, "random", p)?;
                    }
                    for c in candidates {
                        check(i, "random candidate", &c.provider)?;
                    }
                }
                // `cev`/`llm` rules route to whatever provider+model the
                // classifier picked (via `ChatRequest.routes`), not to a
                // provider named in config, so there's nothing to check here.
                RouterRule::Cev { .. } | RouterRule::Llm => {}
            }
        }

        let mut warnings = Vec::new();
        let has_terminal =
            self.routers.iter().any(|r| matches!(r, RouterRule::Fallback { .. } | RouterRule::Random { .. }));
        if !has_terminal {
            warnings.push(
                "no terminal 'fallback' (or 'random') rule in [routers]; requests matching no rule will fail with 'no provider'"
                    .to_string(),
            );
        }

        Ok(warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_from(toml_text: &str) -> Config {
        toml::from_str(toml_text).unwrap()
    }

    const BASE: &str = r#"
        [[providers]]
        name = "local"
        format = "openai"
        base_url = "http://localhost:8080/v1"
    "#;

    #[test]
    fn validate_accepts_known_provider_references() {
        let config = config_from(&format!("{BASE}\n[[routers]]\ntype = \"fallback\"\nproviders = [\"local\"]\n"));
        assert!(config.validate().unwrap().is_empty());
    }

    #[test]
    fn validate_rejects_unknown_provider_in_rule() {
        let config = config_from(&format!(
            "{BASE}\n[[routers]]\ntype = \"prefix\"\nmodel_prefix = \"gpt-\"\nprovider = \"nope\"\n"
        ));
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("unknown provider 'nope'"), "{err}");
    }

    #[test]
    fn validate_rejects_duplicate_provider_names() {
        let config = config_from(&format!("{BASE}{BASE}"));
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("duplicate provider name 'local'"), "{err}");
    }

    #[test]
    fn validate_warns_when_no_terminal_rule() {
        let config = config_from(&format!(
            "{BASE}\n[[routers]]\ntype = \"prefix\"\nmodel_prefix = \"gpt-\"\nprovider = \"local\"\n"
        ));
        let warnings = config.validate().unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("terminal"));
    }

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
    fn api_keys_take_limits() {
        let config: Config = toml::from_str(
            r#"
            providers = []
            [server.api_keys]
            laptop = "ROUTER_KEY_LAPTOP"
            livetranslate = { env = "ROUTER_KEY_LT", providers = ["anthropic"], models = ["claude-"], budget_usd = 5.0, requests_per_min = 60 }
            "#,
        )
        .unwrap();
        let laptop = config.server.api_keys["laptop"].limits();
        assert_eq!(laptop.env, "ROUTER_KEY_LAPTOP");
        assert!(!laptop.is_limited());
        let lt = config.server.api_keys["livetranslate"].limits();
        assert_eq!(lt.env, "ROUTER_KEY_LT");
        assert_eq!(lt.providers, ["anthropic"]);
        assert_eq!(lt.budget_usd, Some(5.0));
        assert_eq!(lt.requests_per_min, Some(60));
        assert!(lt.is_limited());
        assert!(lt.allows_model("claude-opus-5-5") && !lt.allows_model("gpt-4o"));
        assert!(lt.allows_provider("anthropic") && !lt.allows_provider("openai"));
        assert_eq!(config.server.key_spend_file, "key-spend.json");
        assert_eq!(lt.daily_budget_usd, None);

        // A misspelled limit is an error, not a silently unlimited key.
        for typo in [r#"lt = { env = "K", budget = 5.0 }"#, r#"lt = { env = "K", daily_budget = 1.0 }"#] {
            let parsed = toml::from_str::<Config>(&format!("providers = []\n[server.api_keys]\n{typo}\n"));
            assert!(parsed.is_err(), "{typo}");
        }
    }

    #[test]
    fn a_key_takes_a_daily_budget_alongside_its_total_one() {
        let config: Config = toml::from_str(
            r#"
            providers = []
            [server.api_keys]
            livetranslate = { env = "ROUTER_KEY_LT", providers = ["anthropic"], models = ["claude-"], budget_usd = 5.0, daily_budget_usd = 1.0 }
            daily_only = { env = "ROUTER_KEY_D", daily_budget_usd = 0.5 }
            "#,
        )
        .unwrap();
        let lt = config.server.api_keys["livetranslate"].limits();
        assert_eq!((lt.budget_usd, lt.daily_budget_usd), (Some(5.0), Some(1.0)));
        // A daily budget alone limits the key (to the chat endpoints, which
        // are the ones that count spend).
        let daily_only = config.server.api_keys["daily_only"].limits();
        assert_eq!((daily_only.budget_usd, daily_only.daily_budget_usd), (None, Some(0.5)));
        assert!(daily_only.is_limited());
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

        let mut names: Vec<_> = config.server.api_keys.iter().map(|(n, v)| (n.as_str(), v.limits().env)).collect();
        names.sort();
        assert_eq!(names, [("ci", "ROUTER_KEY_CI".to_string()), ("laptop", "ROUTER_KEY_LAPTOP".to_string())]);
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

    #[test]
    fn model_facts_parse_and_reject_typos() {
        let base = "[[providers]]\nname = \"p\"\nformat = \"ollama\"\nbase_url = \"http://x\"\ncost_per_1m_tokens = 0.0\nquality = 0\n";
        let config: Config = toml::from_str(&format!(
            "{base}[models.\"gemma3:4b\"]\nfamily = \"gemma3\"\ncontext_window = 131072\ninput_modalities = [\"text\", \"image\"]\noutput_modalities = []\n"
        ))
        .unwrap();
        let facts = &config.models["gemma3:4b"];
        assert_eq!(facts.family.as_deref(), Some("gemma3"));
        assert_eq!(facts.context_window, Some(131072));
        assert_eq!(facts.input_modalities, Some(vec![crate::kbm::Modality::Text, crate::kbm::Modality::Image]));
        assert_eq!(facts.output_modalities, Some(vec![]));

        // A modality kbm has no term for, or a misspelt field, stops startup.
        assert!(toml::from_str::<Config>(&format!("{base}[models.m]\ninput_modalities = [\"images\"]\n")).is_err());
        assert!(toml::from_str::<Config>(&format!("{base}[models.m]\ncontext_length = 8192\n")).is_err());
    }
}
