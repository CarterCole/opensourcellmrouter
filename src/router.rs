//! Resolves a request's `model` to a [`Provider`] by walking the
//! `routers` chain from config in order.
//!
//! Each [`RouterRule`] either decides a provider for the request, or
//! "passes through" so the next rule gets a chance. The first decision wins.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, bail};
use rand::seq::SliceRandom;
use serde::Deserialize;

use crate::canonical::RouteChoice;
use crate::config::{Config, ModelFacts, ProviderConfig, RandomCandidate, RouterRule};
use crate::health::HealthRegistry;
use crate::provider::{ModelInfo, Provider};

/// A model ID without a trailing snapshot date: `claude-opus-4-5-20251101`
/// becomes `claude-opus-4-5`. Anthropic's API lists some models only by dated
/// snapshot, while price pages name the alias.
fn alias_of(model: &str) -> &str {
    match model.rsplit_once('-') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => model,
    }
}

/// Models `provider` has prices for (from `pricing_file`) that discovery
/// didn't report. Called after discovery, so an entry here is a price that
/// no request to this provider's live model list can match.
fn unreported_priced_models(
    provider: &str,
    model_info: &HashMap<(String, String), ModelInfo>,
    discovered: &HashSet<String>,
) -> Vec<String> {
    // A priced alias counts as reported when the API lists its dated snapshot.
    let mut reported: HashSet<&str> = HashSet::new();
    for id in discovered {
        reported.insert(id.as_str());
        reported.insert(alias_of(id));
    }
    let mut missing: Vec<String> = model_info
        .keys()
        .filter(|(p, m)| p == provider && !reported.contains(m.as_str()))
        .map(|(_, m)| m.clone())
        .collect();
    missing.sort();
    missing
}

/// The JSON layout `scripts/fetch_anthropic_prices.py` writes: prices in
/// USD per 1M tokens, keyed by model ID. Extra fields (`source`,
/// `fetched_at`) are ignored.
#[derive(Deserialize)]
struct PricingFile {
    models: HashMap<String, PricingFileEntry>,
}

#[derive(Deserialize)]
struct PricingFileEntry {
    prompt: f64,
    completion: f64,
}

/// Reads a provider's `pricing_file`. A missing or malformed file is a
/// startup error, so a typo can't silently fall back to `cost_per_1m_tokens`.
/// Folds discovered info into an entry already loaded from `pricing_file`.
/// Discovery often reports no prices (Anthropic's `/models` has none), so a
/// missing field never overwrites a known one.
fn merge_model_info(existing: &mut ModelInfo, discovered: ModelInfo) {
    existing.context_length = discovered.context_length.or(existing.context_length);
    existing.prompt_cost_per_1m = discovered.prompt_cost_per_1m.or(existing.prompt_cost_per_1m);
    existing.completion_cost_per_1m = discovered.completion_cost_per_1m.or(existing.completion_cost_per_1m);
    if discovered.input_modalities.is_some() {
        existing.input_modalities = discovered.input_modalities;
    }
    if discovered.output_modalities.is_some() {
        existing.output_modalities = discovered.output_modalities;
    }
    if !discovered.capabilities.is_empty() {
        existing.capabilities = discovered.capabilities;
    }
    if discovered.family.is_some() {
        existing.family = discovered.family;
    }
}

fn load_pricing_file(path: &str) -> anyhow::Result<Vec<ModelInfo>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading pricing_file {path}"))?;
    parse_pricing_json(&text).with_context(|| format!("parsing pricing_file {path}"))
}

fn parse_pricing_json(text: &str) -> anyhow::Result<Vec<ModelInfo>> {
    let file: PricingFile = serde_json::from_str(text)?;
    Ok(file
        .models
        .into_iter()
        .map(|(id, price)| ModelInfo {
            input_modalities: None,
            output_modalities: None,
            capabilities: Vec::new(),
            family: None,
            id,
            context_length: None,
            prompt_cost_per_1m: Some(price.prompt),
            completion_cost_per_1m: Some(price.completion),
        })
        .collect())
}

#[derive(Clone, Copy)]
enum Direction {
    Lower,
    Higher,
}
use Direction::{Higher, Lower};

/// The capability an Ollama-format server reports in `POST /api/show` for a
/// model it can answer typed decisions with, at `POST /v1/systemone` (Jev /
/// System One wire format). vulcan-llm reports it for every model it serves.
pub const DECISION_CAPABILITY: &str = "decision";

pub struct ModelRouter {
    providers: HashMap<String, Provider>,
    provider_configs: HashMap<String, ProviderConfig>,
    rules: Vec<RouterRule>,
    /// Models each provider reports having available, populated by
    /// [`Self::discover_models`]. Empty (and every [`RouterRule::Discover`]
    /// passes through) until that's been called.
    available_models: HashMap<String, HashSet<String>>,
    /// Capabilities (e.g. `"vision"`, `"tools"`, `"coding"`) each discovered
    /// model reports, keyed by model name alone — not provider+model, since
    /// capability is a property of the model and a single Ollama provider
    /// can host many models with different capabilities. Populated by
    /// [`Self::discover_models`]. A model with no entry here is treated as
    /// supporting everything (permissive default) — see [`Self::supports`].
    model_capabilities: HashMap<String, HashSet<String>>,
    /// Per-model details (pricing, context length) each provider reports,
    /// keyed by `(provider, model)`. Populated by [`Self::discover_models`]
    /// for providers that report them (OpenRouter).
    model_info: HashMap<(String, String), ModelInfo>,
    /// Extra capability tags declared in config (`[model_capabilities]`),
    /// keyed by model id. Merged into [`Self::model_capabilities`] at the end
    /// of [`Self::discover_models`] so manual labels (e.g. `"uncensored"`) sit
    /// alongside discovered ones.
    config_model_capabilities: HashMap<String, Vec<String>>,
    /// Facts about models from `[models."<id>"]` config entries, for
    /// `GET /v1/models.jsonld` (see [`crate::kbm`]).
    model_facts: HashMap<String, ModelFacts>,
    /// Upstream health, consulted by every rule (see [`crate::health`]).
    health: Arc<HealthRegistry>,
    /// Models each provider's own `/api/show` says can answer decisions
    /// ([`DECISION_CAPABILITY`]), keyed by provider. Kept apart from
    /// [`Self::model_capabilities`], which is keyed by model alone: the same
    /// model name on a plain Ollama would otherwise borrow the capability from
    /// a server that has the endpoint. Sorted, so the pick is stable.
    decision_models: BTreeMap<String, BTreeSet<String>>,
}

/// Upstreams a failover re-route must not land on: whole providers (that
/// couldn't be reached, or rejected the key) and single provider/model pairs.
#[derive(Debug, Default, Clone)]
pub struct Avoid {
    pub providers: Vec<String>,
    pub upstreams: Vec<(String, String)>,
}

impl Avoid {
    fn blocks(&self, provider: &str, model: &str) -> bool {
        self.providers.iter().any(|p| p == provider) || self.upstreams.iter().any(|(p, m)| p == provider && m == model)
    }
}

impl ModelRouter {
    pub fn from_config(config: &Config) -> anyhow::Result<Self> {
        let mut providers = HashMap::new();
        let mut provider_configs = HashMap::new();
        let mut model_info = HashMap::new();
        for provider_config in &config.providers {
            // Check API key env var if declared. A provider whose key is
            // missing is skipped entirely so requests never get routed to it.
            if let Some(var) = &provider_config.api_key_env {
                let missing = matches!(std::env::var(var), Ok(v) if v.is_empty()) || std::env::var(var).is_err();
                if missing {
                    tracing::warn!("skipping provider '{}': ${var} is not set", provider_config.name);
                    continue;
                }
            }
            providers.insert(provider_config.name.clone(), Provider::from_config(provider_config));
            provider_configs.insert(provider_config.name.clone(), provider_config.clone());
            if let Some(path) = &provider_config.pricing_file {
                for info in load_pricing_file(path)? {
                    model_info.insert((provider_config.name.clone(), info.id.clone()), info);
                }
            }
        }

        if providers.is_empty() {
            bail!("no providers available (all require API keys that are not set)");
        }

        let health = Arc::new(HealthRegistry::new(config.health.clone()));
        for name in providers.keys() {
            health.track(name, crate::health::PROVIDER_WIDE);
        }
        for rule in &config.routers {
            if let RouterRule::Random { candidates, .. } = rule {
                for c in candidates.iter().filter(|c| providers.contains_key(&c.provider)) {
                    health.track(&c.provider, &c.model);
                }
            }
        }

        Ok(ModelRouter {
            health,
            providers,
            provider_configs,
            rules: config.routers.clone(),
            available_models: HashMap::new(),
            model_capabilities: HashMap::new(),
            model_info,
            config_model_capabilities: config.model_capabilities.clone(),
            model_facts: config.models.clone(),
            decision_models: BTreeMap::new(),
        })
    }

    /// Queries every provider for the models it currently has available
    /// (see [`Provider::list_models`]) and caches the result for
    /// [`RouterRule::Discover`] rules. Also fetches each discovered model's
    /// capabilities, family and context window (see [`Provider::show_model`]) for
    /// [`Self::resolve`]'s capability filtering. Best-effort throughout: a
    /// provider or model that's unreachable is logged as a warning and left
    /// with no known models/capabilities, so `discover` rules pass through
    /// and capability checks fall back to the permissive default.
    pub async fn discover_models(&mut self, client: &reqwest::Client) {
        // applied after the loop, which borrows `self.providers`
        let mut found: Vec<(String, Vec<String>)> = Vec::new();
        let mut decision: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (name, provider) in &self.providers {
            match provider.list_models(client).await {
                Ok(infos) if !infos.is_empty() => {
                    let models: Vec<String> = infos.iter().map(|m| m.id.clone()).collect();
                    tracing::info!("provider '{name}' reports {} model(s)", models.len());
                    for info in infos {
                        let key = (name.clone(), info.id.clone());
                        match self.model_info.get_mut(&key) {
                            Some(existing) => merge_model_info(existing, info),
                            None => {
                                self.model_info.insert(key, info);
                            }
                        }
                    }
                    for model in &models {
                        // Capabilities come from two sources: tags derived from
                        // the model's reported `supported_parameters`/modalities
                        // (openai-format providers like numes/OpenRouter — stored
                        // on `ModelInfo.capabilities`), and Ollama's `/api/show`
                        // (empty for non-Ollama, so no extra HTTP cost). Union them.
                        let mut caps: HashSet<String> = self
                            .model_info
                            .get(&(name.clone(), model.clone()))
                            .map(|i| i.capabilities.iter().cloned().collect())
                            .unwrap_or_default();
                        match provider.show_model(client, model).await {
                            Ok(shown) => {
                                if shown.capabilities.iter().any(|c| c == DECISION_CAPABILITY) {
                                    decision.entry(name.clone()).or_default().insert(model.clone());
                                }
                                if let Some(info) = self.model_info.get_mut(&(name.clone(), model.clone())) {
                                    info.family = shown.family.or(info.family.take());
                                    info.context_length = shown.context_length.or(info.context_length);
                                    if let Some((input, output)) = shown.modalities {
                                        info.input_modalities.get_or_insert(input);
                                        info.output_modalities.get_or_insert(output);
                                    }
                                }
                                caps.extend(shown.capabilities);
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "failed to fetch capabilities for model '{model}' on provider '{name}': {err:#}"
                                );
                            }
                        }
                        if !caps.is_empty() {
                            tracing::info!("model '{model}' on provider '{name}' capabilities: {caps:?}");
                            self.model_capabilities.insert(model.clone(), caps);
                        }
                    }
                    let discovered: HashSet<String> = models.iter().cloned().collect();
                    for missing in unreported_priced_models(name, &self.model_info, &discovered) {
                        tracing::warn!(
                            "pricing_file for provider '{name}' prices model '{missing}', which the provider doesn't report; check the ID or rerun the price scraper"
                        );
                    }
                    found.push((name.clone(), models));
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::warn!("failed to list models for provider '{name}': {err:#}");
                }
            }
        }
        for (name, models) in found {
            self.set_available(&name, models);
        }
        for (name, models) in &decision {
            tracing::info!("provider '{name}' answers decisions (POST /v1/systemone) with {} model(s)", models.len());
        }
        self.decision_models = decision;

        // Fold in config-declared labels (`[model_capabilities]`), e.g.
        // `"uncensored"`, which no provider reports. Applied last so they
        // attach even to models that weren't discovered, and union with any
        // discovered capabilities rather than replacing them.
        for (model, extra) in &self.config_model_capabilities {
            if extra.is_empty() {
                continue;
            }
            self.model_capabilities.entry(model.clone()).or_default().extend(extra.iter().cloned());
            tracing::info!("model '{model}' gains config capabilities: {extra:?}");
        }

        let served: HashSet<String> = self.known_models().into_iter().map(|(model, _)| model).collect();
        let mut unserved: Vec<&String> = self.model_facts.keys().filter(|m| !served.contains(*m)).collect();
        unserved.sort();
        for model in unserved {
            tracing::warn!("[models] describes '{model}', which no provider serves; it isn't listed");
        }
    }

    /// The `[models."<id>"]` config entry for `model`, if there is one.
    pub fn configured_facts(&self, model: &str) -> Option<&ModelFacts> {
        self.model_facts.get(model)
    }

    /// Records `models` as what `provider` currently serves, for `discover`
    /// rules. When a `discover` rule names `provider`, each model is also
    /// registered with the health tracker, so `GET /health/upstreams` (and the
    /// dashboard's upstream chips) list it from startup rather than only after
    /// its first request. Other providers' discovered models aren't
    /// registered: numes alone reports hundreds that nothing routes to.
    fn set_available(&mut self, provider: &str, models: Vec<String>) {
        let routed = self.rules.iter().any(|r| matches!(r, RouterRule::Discover { provider: p } if p == provider));
        if routed {
            for model in &models {
                self.health.track(provider, model);
            }
        }
        self.available_models.insert(provider.to_string(), models.into_iter().collect());
    }

    /// Details `provider` reported for `model` during discovery (pricing and
    /// context length, where the provider sends them). `None` if discovery
    /// hasn't seen that pair.
    pub fn model_info(&self, provider: &str, model: &str) -> Option<&ModelInfo> {
        self.model_info.get(&(provider.to_string(), model.to_string()))
    }

    /// Cost in USD per 1M tokens used for scoring `model` on `provider`.
    /// If discovery reported both input and output prices for that model,
    /// this is the 3:1 input:output blend; otherwise the provider's
    /// configured `cost_per_1m_tokens`.
    fn cost_for(&self, provider: &str, pc: &ProviderConfig, model: &str) -> f64 {
        // A dated snapshot (`claude-opus-4-5-20251101`) falls back to its alias's prices.
        let info = self.model_info(provider, model).or_else(|| self.model_info(provider, alias_of(model)));
        match info {
            Some(ModelInfo { prompt_cost_per_1m: Some(prompt), completion_cost_per_1m: Some(completion), .. }) => {
                (3.0 * prompt + completion) / 4.0
            }
            _ => pc.cost_per_1m_tokens,
        }
    }

    /// Dollars a request that used `usage` cost on `provider`/`model`: the
    /// model's own input and output prices when `pricing_file` or discovery
    /// gave them, else the provider's `cost_per_1m_tokens` for every token.
    /// `0` for a provider that isn't configured (e.g. a plugin answered).
    pub fn request_cost(&self, provider: &str, model: &str, usage: &crate::canonical::Usage) -> f64 {
        let (input, output) = (f64::from(usage.input_tokens), f64::from(usage.output_tokens));
        let info = self.model_info(provider, model).or_else(|| self.model_info(provider, alias_of(model)));
        match info {
            Some(ModelInfo { prompt_cost_per_1m: Some(prompt), completion_cost_per_1m: Some(completion), .. }) => {
                (input * prompt + output * completion) / 1e6
            }
            _ => self.provider_configs.get(provider).map_or(0.0, |pc| pc.cost_per_1m_tokens * (input + output) / 1e6),
        }
    }

    /// Whether `model` supports every capability in `needed`. A model with
    /// no known capabilities (not Ollama, or not yet/never discovered) is
    /// treated as supporting everything — capability filtering is opt-in by
    /// virtue of being discoverable, not a default restriction.
    fn supports(&self, model: &str, needed: &[String]) -> bool {
        match self.model_capabilities.get(model) {
            Some(caps) => needed.iter().all(|c| caps.contains(c)),
            None => true,
        }
    }

    /// Capabilities the provider reported for `model` (Ollama's `/api/show`),
    /// sorted. `None` when none are known.
    pub fn capabilities_of(&self, model: &str) -> Option<Vec<String>> {
        let mut caps: Vec<String> = self.model_capabilities.get(model)?.iter().cloned().collect();
        caps.sort();
        Some(caps)
    }

    /// The provider to send a decision (`POST /v1/systemone`) to: one whose
    /// own `/api/show` reported [`DECISION_CAPABILITY`] for `model`, or, with
    /// no model named, the first provider (by name) that reported it for any
    /// model, which then answers with whatever model it has loaded. `None`
    /// when no provider has the endpoint for it.
    pub fn decision_provider(&self, model: Option<&str>) -> Option<&Provider> {
        self.decision_models
            .iter()
            .find(|(_, models)| model.is_none_or(|m| models.contains(m)))
            .and_then(|(provider, _)| self.providers.get(provider))
    }

    /// Upstream health shared with the server (which records outcomes) and
    /// the probe task.
    pub fn health(&self) -> &Arc<HealthRegistry> {
        &self.health
    }

    /// Every loaded provider, for the probe task.
    pub fn providers(&self) -> impl Iterator<Item = &Provider> {
        self.providers.values()
    }

    /// Look up a provider by name directly, bypassing the `routers` chain.
    /// Used when a plugin (e.g. `pareto-router`) forces a specific provider.
    pub fn provider(&self, name: &str) -> Option<&Provider> {
        self.providers.get(name)
    }

    /// The provider that hosts `model`, for the non-chat passthrough endpoints
    /// (`/embeddings`, `/images`, `/audio/*`) which route by model name rather
    /// than through the `routers` chain. Consults the models discovered at
    /// startup (and any rule rewrite/`random` targets), the same set
    /// [`Self::known_models`] exposes via `GET /v1/models`. Returns the first
    /// provider found for `model`, or `None` if no configured provider offers
    /// it.
    pub fn provider_for_model(&self, model: &str) -> Option<&Provider> {
        self.known_models()
            .into_iter()
            .find(|(m, _)| m == model)
            .and_then(|(_, provider)| self.providers.get(&provider))
    }

    /// Resolve the requested model to a provider and the model name to send
    /// it (after any `rewrite_model`). `tags` are the classifier tags
    /// assigned to this request (see [`crate::classifiers`]), consulted by
    /// [`RouterRule::Tag`] rules; `routes` are the models classifiers picked
    /// for it, consulted by [`RouterRule::Cev`] and [`RouterRule::Llm`]
    /// rules, each for its own classifier's pick. `needed` is
    /// what the request structurally requires (see
    /// [`crate::canonical::ChatRequest::needed_capabilities`]); a rule whose
    /// candidate model doesn't support everything in `needed` is treated as
    /// a non-match and the chain continues to the next rule, the same way
    /// `Price`/`Latency`/`Throughput` already skip candidates that fail a
    /// numeric threshold.
    ///
    /// A convenience wrapper over [`Self::resolve_excluding`] with nothing
    /// excluded; `dispatch` calls `resolve_excluding` directly so its failover
    /// loop can drop providers that just failed.
    #[allow(dead_code)]
    pub fn resolve(
        &self,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        needed: &[String],
    ) -> Option<(&Provider, String)> {
        self.resolve_excluding(model, tags, routes, needed, &[])
    }

    /// [`Self::resolve`], but treating every provider named in `excluded` as
    /// nonexistent. See [`Self::resolve_avoiding`].
    pub fn resolve_excluding(
        &self,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        needed: &[String],
        excluded: &[String],
    ) -> Option<(&Provider, String)> {
        let avoid = Avoid { providers: excluded.to_vec(), upstreams: Vec::new() };
        self.resolve_avoiding(model, tags, routes, needed, &avoid)
    }

    /// [`Self::resolve`], skipping upstreams in `avoid` (`server::dispatch`'s
    /// failover loop adds the ones that just failed). Every rule considers
    /// only candidates whose provider is loaded, whose model supports
    /// `needed`, and which [`HealthRegistry::available`] says are healthy; a
    /// rule left with none passes through, exactly as if they weren't
    /// configured. If health rules out everything, the chain runs again
    /// ignoring health — better a request to an ejected upstream than a
    /// certain failure.
    pub fn resolve_avoiding(
        &self,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        needed: &[String],
        avoid: &Avoid,
    ) -> Option<(&Provider, String)> {
        let usable = |p: &str, m: &str| {
            self.providers.get(p).is_some_and(|prov| prov.limits().check(m).is_ok())
                && !avoid.blocks(p, m)
                && self.supports(m, needed)
        };
        let healthy = |p: &str, m: &str| usable(p, m) && self.health.available(p, m);
        self.walk(model, tags, routes, &healthy).or_else(|| {
            let picked = self.walk(model, tags, routes, &usable);
            if let Some((provider, target)) = &picked {
                tracing::warn!("every candidate for '{model}' is ejected; trying {}/{target} anyway", provider.name);
            }
            picked
        })
    }

    /// When [`Self::resolve_avoiding`] found nothing, whether that's only
    /// because of rate limits: if a candidate would be picked ignoring them,
    /// how long until its provider has budget again.
    pub fn rate_limited_for(
        &self,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        needed: &[String],
        avoid: &Avoid,
    ) -> Option<std::time::Duration> {
        let unlimited =
            |p: &str, m: &str| self.providers.contains_key(p) && !avoid.blocks(p, m) && self.supports(m, needed);
        let (provider, target) = self.walk(model, tags, routes, &unlimited)?;
        provider.limits().check(&target).err()
    }

    fn walk(
        &self,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        ok: &dyn Fn(&str, &str) -> bool,
    ) -> Option<(&Provider, String)> {
        for rule in &self.rules {
            if let Some((name, target_model)) = self.apply_rule(rule, model, tags, routes, ok)
                && let Some(provider) = self.providers.get(&name)
            {
                return Some((provider, target_model));
            }
        }
        None
    }

    /// Every model name the router can serve, with the provider that would
    /// serve it: models discovered from providers at startup (Ollama), plus
    /// any `rewrite_model` targets and `random` candidates named in rules.
    /// Sorted and de-duplicated for `GET /v1/models`.
    pub fn known_models(&self) -> Vec<(String, String)> {
        let mut models: Vec<(String, String)> = Vec::new();

        for (provider, discovered) in &self.available_models {
            for model in discovered {
                models.push((model.clone(), provider.clone()));
            }
        }

        for rule in &self.rules {
            match rule {
                RouterRule::Prefix { provider, rewrite_model: Some(model), .. }
                | RouterRule::Tag { provider, rewrite_model: Some(model), .. } => {
                    models.push((model.clone(), provider.clone()));
                }
                RouterRule::Random { candidates, .. } => {
                    for c in candidates {
                        models.push((c.model.clone(), c.provider.clone()));
                    }
                }
                _ => {}
            }
        }

        models.retain(|(_, provider)| self.providers.contains_key(provider));
        models.sort();
        models.dedup();
        models
    }

    /// What `rule` picks for this request, considering only `(provider,
    /// model)` candidates `ok` accepts.
    fn apply_rule(
        &self,
        rule: &RouterRule,
        model: &str,
        tags: &[String],
        routes: &[RouteChoice],
        ok: &dyn Fn(&str, &str) -> bool,
    ) -> Option<(String, String)> {
        match rule {
            RouterRule::Prefix { model_prefix, provider, rewrite_model } => {
                let target = rewrite_model.clone().unwrap_or_else(|| model.to_string());
                (model.starts_with(model_prefix.as_str()) && ok(provider, &target)).then(|| (provider.clone(), target))
            }
            RouterRule::Tag { tag, provider, rewrite_model } => {
                let target = rewrite_model.clone().unwrap_or_else(|| model.to_string());
                (tags.iter().any(|t| t == tag) && ok(provider, &target)).then(|| (provider.clone(), target))
            }
            RouterRule::Price { providers, max_cost_per_1m_tokens } => self.best_by(
                providers,
                ok,
                *max_cost_per_1m_tokens,
                model,
                |name, pc| Some(self.cost_for(name, pc, model)),
                Lower,
            ),
            // Measured latency where there is some, else the configured figure.
            RouterRule::Latency { providers, max_latency_ms } => self.best_by(
                providers,
                ok,
                *max_latency_ms,
                model,
                |name, pc| self.health.latency_ms(name, model).or(pc.latency_ms),
                Lower,
            ),
            RouterRule::Throughput { providers, min_tokens_per_sec } => {
                self.best_by(providers, ok, *min_tokens_per_sec, model, |_, pc| pc.throughput_tokens_per_sec, Higher)
            }
            RouterRule::Random { providers, rewrite_model, candidates, weighted } => {
                let pairs: Vec<(String, String)> = if !candidates.is_empty() {
                    candidates
                        .iter()
                        .filter(|c| ok(&c.provider, &c.model))
                        .map(|RandomCandidate { provider, model }| (provider.clone(), model.clone()))
                        .collect()
                } else {
                    let target = rewrite_model.clone().unwrap_or_else(|| model.to_string());
                    self.candidate_names(providers)
                        .filter(|name| ok(name, &target))
                        .map(|name| (name, target.clone()))
                        .collect()
                };
                let mut rng = rand::thread_rng();
                if *weighted {
                    pairs.choose_weighted(&mut rng, |(p, m)| self.health.weight(p, m)).ok().cloned()
                } else {
                    pairs.choose(&mut rng).cloned()
                }
            }
            RouterRule::Discover { provider } => (ok(provider, model)
                && self.available_models.get(provider).is_some_and(|models| models.contains(model)))
            .then(|| (provider.clone(), model.to_string())),
            RouterRule::Fallback { providers, quality_bias, rewrite_model } => {
                let target = rewrite_model.as_deref().unwrap_or(model);
                let mut scored: Vec<(String, f64)> = self
                    .candidate_names(providers)
                    .filter(|name| ok(name, target))
                    .filter_map(|name| {
                        let pc = self.provider_configs.get(&name)?;
                        let cost = self.cost_for(&name, pc, target);
                        let score = quality_bias * pc.quality - (1.0 - quality_bias) * cost;
                        Some((name, score))
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                scored.into_iter().next().map(|(name, _)| (name, target.to_string()))
            }
            RouterRule::Cev { min_confidence } => routes
                .iter()
                .find(|route| route.classifier == "cev")
                .filter(|route| route.confidence >= *min_confidence && ok(&route.provider, &route.model))
                .map(|route| (route.provider.clone(), route.model.clone())),
            RouterRule::Llm => routes
                .iter()
                .find(|route| route.classifier == "llm")
                .filter(|route| ok(&route.provider, &route.model))
                .map(|route| (route.provider.clone(), route.model.clone())),
        }
    }

    fn candidate_names<'a>(&'a self, providers: &'a [String]) -> Box<dyn Iterator<Item = String> + 'a> {
        if providers.is_empty() {
            Box::new(self.provider_configs.keys().cloned())
        } else {
            Box::new(providers.iter().cloned())
        }
    }

    /// Picks the candidate that optimizes `metric` (lowest, for
    /// [`Direction::Lower`], or highest, for [`Direction::Higher`]).
    /// Candidates for which `metric` returns `None`, or which fail
    /// `threshold` (≤ for `Lower`, ≥ for `Higher`), are excluded. Returns
    /// `None` (pass through) if no candidate qualifies.
    fn best_by(
        &self,
        providers: &[String],
        ok: &dyn Fn(&str, &str) -> bool,
        threshold: Option<f64>,
        model: &str,
        metric: impl Fn(&str, &ProviderConfig) -> Option<f64>,
        direction: Direction,
    ) -> Option<(String, String)> {
        let mut best: Option<(String, f64)> = None;

        for name in self.candidate_names(providers).filter(|name| ok(name, model)) {
            let Some(pc) = self.provider_configs.get(&name) else { continue };
            let Some(value) = metric(&name, pc) else { continue };

            if let Some(threshold) = threshold {
                let qualifies = match direction {
                    Direction::Lower => value <= threshold,
                    Direction::Higher => value >= threshold,
                };
                if !qualifies {
                    continue;
                }
            }

            let better = match &best {
                None => true,
                Some((_, best_value)) => match direction {
                    Direction::Lower => value < *best_value,
                    Direction::Higher => value > *best_value,
                },
            };
            if better {
                best = Some((name, value));
            }
        }

        best.map(|(name, _)| (name, model.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn two_model_random_router() -> ModelRouter {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "p"
            format = "openai"
            base_url = "http://localhost:8080/v1"

            [[routers]]
            type = "random"
            candidates = [{ provider = "p", model = "a" }, { provider = "p", model = "b" }]
            "#,
        )
        .unwrap();
        ModelRouter::from_config(&config).unwrap()
    }

    #[test]
    fn routing_skips_ejected_upstreams_and_avoided_pairs() {
        use crate::health::FailureKind;
        let router = two_model_random_router();
        router.health().record_failure("p", "a", FailureKind::Permanent, "410");
        for _ in 0..20 {
            assert_eq!(router.resolve("x", &[], &[], &[]).unwrap().1, "b");
        }
        // Avoiding "b" too leaves only the ejected "a": routing tries it
        // anyway rather than failing for certain.
        let avoid = Avoid { providers: vec![], upstreams: vec![("p".into(), "b".into())] };
        assert_eq!(router.resolve_avoiding("x", &[], &[], &[], &avoid).unwrap().1, "a");
        // Avoiding the whole provider leaves nothing.
        let avoid = Avoid { providers: vec!["p".into()], upstreams: vec![] };
        assert!(router.resolve_avoiding("x", &[], &[], &[], &avoid).is_none());
    }

    #[test]
    fn weighted_random_prefers_fast_healthy_upstreams() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "p"
            format = "openai"
            base_url = "http://localhost:8080/v1"

            [[routers]]
            type = "random"
            weighted = true
            candidates = [{ provider = "p", model = "fast" }, { provider = "p", model = "slow" }]
            "#,
        )
        .unwrap();
        let router = ModelRouter::from_config(&config).unwrap();
        router.health().record_success("p", "fast", std::time::Duration::from_millis(200));
        router.health().record_success("p", "slow", std::time::Duration::from_secs(30));
        let fast = (0..2000).filter(|_| router.resolve("x", &[], &[], &[]).unwrap().1 == "fast").count();
        // Weights: 1/sqrt(0.2) ≈ 2.24 vs 1/sqrt(30) ≈ 0.18, so ~92% fast.
        assert!(fast > 1700, "fast picked {fast}/2000");
    }

    #[test]
    fn latency_rule_uses_measured_latency_over_configured() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "claims-fast"
            format = "openai"
            base_url = "http://localhost:8080/v1"
            latency_ms = 100

            [[providers]]
            name = "is-fast"
            format = "openai"
            base_url = "http://localhost:9090/v1"
            latency_ms = 500

            [[routers]]
            type = "latency"
            "#,
        )
        .unwrap();
        let router = ModelRouter::from_config(&config).unwrap();
        assert_eq!(router.resolve("m", &[], &[], &[]).unwrap().0.name, "claims-fast");
        router.health().record_success("claims-fast", "m", std::time::Duration::from_secs(4));
        router.health().record_success("is-fast", "m", std::time::Duration::from_millis(300));
        assert_eq!(router.resolve("m", &[], &[], &[]).unwrap().0.name, "is-fast");
    }

    #[test]
    fn resolve_excluding_skips_failed_provider_and_falls_through() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "primary"
            format = "openai"
            base_url = "http://localhost:8080/v1"
            quality = 90

            [[providers]]
            name = "backup"
            format = "openai"
            base_url = "http://localhost:9090/v1"
            quality = 50

            [[routers]]
            type = "prefix"
            model_prefix = "gpt-"
            provider = "primary"

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap();
        let router = ModelRouter::from_config(&config).unwrap();

        let (provider, _) = router.resolve("gpt-4", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "primary");

        // With "primary" excluded, the prefix rule can't match and the
        // fallback picks the remaining provider.
        let (provider, _) = router.resolve_excluding("gpt-4", &[], &[], &[], &["primary".to_string()]).unwrap();
        assert_eq!(provider.name, "backup");

        // With everything excluded, resolution fails.
        assert!(
            router.resolve_excluding("gpt-4", &[], &[], &[], &["primary".to_string(), "backup".to_string()]).is_none()
        );
    }

    #[test]
    fn known_models_lists_rewrite_targets_and_random_candidates() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "local"
            format = "openai"
            base_url = "http://localhost:8080/v1"

            [[routers]]
            type = "prefix"
            model_prefix = "gpt-"
            provider = "local"
            rewrite_model = "llama3"

            [[routers]]
            type = "random"
            candidates = [{ provider = "local", model = "mistral" }]
            "#,
        )
        .unwrap();
        let router = ModelRouter::from_config(&config).unwrap();

        assert_eq!(
            router.known_models(),
            vec![("llama3".to_string(), "local".to_string()), ("mistral".to_string(), "local".to_string()),]
        );
    }

    #[test]
    fn tag_rule_routes_image_and_video_requests_to_vision_provider() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "local"
            format = "openai"
            base_url = "http://localhost:8080/v1"
            cost_per_1m_tokens = 0.0
            quality = 40

            [[providers]]
            name = "vision-provider"
            format = "openai"
            base_url = "http://localhost:9090/v1"
            cost_per_1m_tokens = 5.0
            quality = 80

            [[routers]]
            type = "tag"
            tag = "vision"
            provider = "vision-provider"
            rewrite_model = "vision-model"

            [[routers]]
            type = "tag"
            tag = "video"
            provider = "vision-provider"
            rewrite_model = "video-model"

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap();

        let router = ModelRouter::from_config(&config).unwrap();

        // A request tagged "vision" by a classifier is routed to the
        // vision-capable provider and rewritten, regardless of `model`.
        let (provider, model) = router.resolve("gpt-4", &["vision".to_string()], &[], &[]).unwrap();
        assert_eq!(provider.name, "vision-provider");
        assert_eq!(model, "vision-model");

        // Likewise for "video".
        let (provider, model) = router.resolve("gpt-4", &["video".to_string()], &[], &[]).unwrap();
        assert_eq!(provider.name, "vision-provider");
        assert_eq!(model, "video-model");

        // No matching tag: the `tag` rules pass through to `fallback`,
        // which picks the highest-scoring provider (here, the
        // higher-quality "vision-provider") and leaves `model` untouched.
        let (provider, model) = router.resolve("gpt-4", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "vision-provider");
        assert_eq!(model, "gpt-4");
    }

    #[test]
    fn discovered_models_of_discover_rule_providers_show_in_health() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "local"
            format = "openai"
            base_url = "http://localhost:8080/v1"

            [[providers]]
            name = "remote"
            format = "openai"
            base_url = "https://api.example.com/v1"

            [[routers]]
            type = "discover"
            provider = "local"

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap();
        let mut router = ModelRouter::from_config(&config).unwrap();
        router.set_available("local", vec!["qwen".to_string(), "llama".to_string()]);
        router.set_available("remote", vec!["gpt-x".to_string()]);

        let listed: HashSet<(String, String)> =
            router.health().snapshot().into_iter().map(|u| (u.provider, u.model)).collect();
        assert!(listed.contains(&("local".to_string(), "qwen".to_string())));
        assert!(listed.contains(&("local".to_string(), "llama".to_string())));
        // no discover rule routes to "remote": only its provider-wide entry
        assert!(!listed.contains(&("remote".to_string(), "gpt-x".to_string())));
        assert!(listed.contains(&("remote".to_string(), crate::health::PROVIDER_WIDE.to_string())));
        // and discovery still feeds the discover rule
        let (provider, model) = router.resolve("qwen", &[], &[], &[]).unwrap();
        assert_eq!((provider.name.as_str(), model.as_str()), ("local", "qwen"));
    }

    #[test]
    fn discover_rule_routes_to_provider_with_matching_model() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "http://localhost:11434"

            [[providers]]
            name = "openai"
            format = "openai"
            base_url = "https://api.openai.com/v1"
            cost_per_1m_tokens = 5.0
            quality = 80

            [[routers]]
            type = "discover"
            provider = "ollama"

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap();

        let mut router = ModelRouter::from_config(&config).unwrap();

        // Before discovery has run, "discover" passes through to fallback.
        let (provider, _) = router.resolve("llama3:8b", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "openai");

        // Simulate discovery having found "llama3:8b" on the ollama provider.
        router.available_models.insert("ollama".to_string(), ["llama3:8b".to_string()].into_iter().collect());

        let (provider, model) = router.resolve("llama3:8b", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "ollama");
        assert_eq!(model, "llama3:8b");

        // A model ollama doesn't report having falls through to fallback.
        let (provider, _) = router.resolve("gpt-4", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "openai");
    }

    fn capability_test_config() -> Config {
        toml::from_str(
            r#"
            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "http://localhost:11434"
            cost_per_1m_tokens = 0.0
            quality = 40

            [[providers]]
            name = "fallback-provider"
            format = "openai"
            base_url = "http://localhost:9090/v1"
            cost_per_1m_tokens = 5.0
            quality = 80

            [[routers]]
            type = "prefix"
            model_prefix = "phi3"
            provider = "ollama"

            [[routers]]
            type = "fallback"
            rewrite_model = "gemma3:latest"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn capability_filter_skips_incapable_candidate_falls_through() {
        let mut router = ModelRouter::from_config(&capability_test_config()).unwrap();
        router.model_capabilities.insert("phi3:mini".to_string(), ["completion".to_string()].into_iter().collect());
        router.model_capabilities.insert(
            "gemma3:latest".to_string(),
            ["completion".to_string(), "vision".to_string()].into_iter().collect(),
        );

        // phi3:mini doesn't support vision, so the prefix rule's pick is
        // rejected; the chain falls through to fallback, whose
        // rewrite_model points at the vision-capable gemma3:latest instead.
        let (provider, model) = router.resolve("phi3:mini", &[], &[], &["vision".to_string()]).unwrap();
        assert_eq!(provider.name, "fallback-provider");
        assert_eq!(model, "gemma3:latest");
    }

    #[test]
    fn capability_filter_routes_directly_when_model_is_capable() {
        let mut router = ModelRouter::from_config(&capability_test_config()).unwrap();
        router
            .model_capabilities
            .insert("phi3:mini".to_string(), ["completion".to_string(), "vision".to_string()].into_iter().collect());

        let (provider, model) = router.resolve("phi3:mini", &[], &[], &["vision".to_string()]).unwrap();
        assert_eq!(provider.name, "ollama");
        assert_eq!(model, "phi3:mini");
    }

    #[test]
    fn capability_filter_permissive_when_model_capabilities_unknown() {
        let router = ModelRouter::from_config(&capability_test_config()).unwrap();

        // No model_capabilities entry at all for phi3:mini: permissive
        // default, routes directly even though "vision" is needed.
        let (provider, model) = router.resolve("phi3:mini", &[], &[], &["vision".to_string()]).unwrap();
        assert_eq!(provider.name, "ollama");
        assert_eq!(model, "phi3:mini");
    }

    #[test]
    fn resolve_returns_none_when_no_candidate_is_capable() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "http://localhost:11434"

            [[routers]]
            type = "prefix"
            model_prefix = "phi3"
            provider = "ollama"
            "#,
        )
        .unwrap();
        let mut router = ModelRouter::from_config(&config).unwrap();
        router.model_capabilities.insert("phi3:mini".to_string(), ["completion".to_string()].into_iter().collect());

        assert!(router.resolve("phi3:mini", &[], &[], &["vision".to_string()]).is_none());
    }

    #[test]
    fn cev_rule_routes_to_the_picked_model_if_confident_enough() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "local"
            format = "openai"
            base_url = "http://localhost:8080/v1"
            quality = 40

            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "http://localhost:11434"
            quality = 80

            [[routers]]
            type = "prefix"
            model_prefix = "local/"
            provider = "local"

            [[routers]]
            type = "cev"
            min_confidence = 0.5

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap();

        let router = ModelRouter::from_config(&config).unwrap();

        let picked = |confidence: f64| RouteChoice {
            classifier: "cev".to_string(),
            decision_id: Some("dec_1".to_string()),
            choice: "small".to_string(),
            provider: "local".to_string(),
            model: "llama3.2-3b".to_string(),
            confidence,
            probabilities: Default::default(),
            adapted: false,
        };

        // A confident pick decides both the provider and the model.
        let (provider, model) = router.resolve("gpt-4", &[], &[picked(0.9)], &[]).unwrap();
        assert_eq!(provider.name, "local");
        assert_eq!(model, "llama3.2-3b");

        // Below `min_confidence`, or with no pick at all, the rule passes
        // through to `fallback`.
        let (provider, model) = router.resolve("gpt-4", &[], &[picked(0.4)], &[]).unwrap();
        assert_eq!(provider.name, "ollama");
        assert_eq!(model, "gpt-4");
        let (provider, _) = router.resolve("gpt-4", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "ollama");

        // Rules earlier in the chain still win over a confident pick.
        let other = RouteChoice { provider: "ollama".to_string(), ..picked(0.9) };
        let (provider, model) = router.resolve("local/x", &[], &[other], &[]).unwrap();
        assert_eq!(provider.name, "local");
        assert_eq!(model, "local/x");
    }

    #[test]
    fn cev_and_llm_rules_each_route_only_their_own_classifiers_picks() {
        let config: Config = toml::from_str(
            r#"
            [[providers]]
            name = "local"
            format = "openai"
            base_url = "http://localhost:8080/v1"

            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "http://localhost:11434"

            [[routers]]
            type = "cev"

            [[routers]]
            type = "llm"

            [[routers]]
            type = "fallback"
            providers = ["ollama"]
            "#,
        )
        .unwrap();
        let router = ModelRouter::from_config(&config).unwrap();

        let picked_by = |classifier: &str| RouteChoice {
            classifier: classifier.to_string(),
            decision_id: None,
            choice: "small".to_string(),
            provider: "local".to_string(),
            model: "llama3.2-3b".to_string(),
            confidence: 1.0,
            probabilities: Default::default(),
            adapted: false,
        };

        // An `llm` pick passes the `cev` rule by and is taken by the `llm` one.
        let (provider, model) = router.resolve("gpt-4", &[], &[picked_by("llm")], &[]).unwrap();
        assert_eq!(provider.name, "local");
        assert_eq!(model, "llama3.2-3b");

        // A pick from some other classifier matches neither.
        let (provider, model) = router.resolve("gpt-4", &[], &[picked_by("other")], &[]).unwrap();
        assert_eq!(provider.name, "ollama");
        assert_eq!(model, "gpt-4");

        // With picks from both, the rule that comes first in the chain
        // decides, whatever order the picks are in.
        let cev = RouteChoice { model: "llama3.2-1b".to_string(), ..picked_by("cev") };
        let (_, model) = router.resolve("gpt-4", &[], &[picked_by("llm"), cev], &[]).unwrap();
        assert_eq!(model, "llama3.2-1b");
    }

    #[test]
    fn eval_example_config_routes_by_model_prefix_deterministically() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/config.eval.example.toml")).unwrap();
        let mut config: Config = toml::from_str(&text).unwrap();
        assert_eq!(config.server.host, "127.0.0.1");
        // Keys may be unset in the test environment; the rules are what's
        // under test here, not key discovery.
        for p in &mut config.providers {
            p.api_key_env = None;
        }
        let router = ModelRouter::from_config(&config).unwrap();

        for (model, want) in [
            ("claude-sonnet-5-5", "anthropic"),
            ("gpt-4o-mini", "openai"),
            ("o3-mini", "openai"),
            ("qwen/qwen3-32b", "openrouter"),
            ("anthropic/claude-sonnet-5-5", "openrouter"),
            ("qwen2.5:7b", "ollama"),
            ("llama3.1:8b", "ollama"),
            ("local-granite", "local-llama"),
            ("something-unknown", "local-llama"),
        ] {
            for _ in 0..5 {
                let (provider, sent) = router.resolve(model, &[], &[], &[]).unwrap();
                assert_eq!(provider.name, want, "model {model}");
                assert_eq!(sent, model, "model {model} must be forwarded unchanged");
            }
        }
    }
}

#[cfg(test)]
mod per_model_cost_tests {
    use super::*;

    #[test]
    fn discovery_without_prices_keeps_pricing_file_prices() {
        let mut existing = ModelInfo {
            input_modalities: None,
            output_modalities: None,
            capabilities: Vec::new(),
            family: None,
            id: "claude-opus-5-5".into(),
            context_length: None,
            prompt_cost_per_1m: Some(5.0),
            completion_cost_per_1m: Some(25.0),
        };
        let discovered = ModelInfo {
            input_modalities: None,
            output_modalities: None,
            capabilities: Vec::new(),
            family: None,
            id: "claude-opus-5-5".into(),
            context_length: Some(200_000),
            prompt_cost_per_1m: None,
            completion_cost_per_1m: None,
        };
        merge_model_info(&mut existing, discovered);
        assert_eq!(existing.prompt_cost_per_1m, Some(5.0));
        assert_eq!(existing.completion_cost_per_1m, Some(25.0));
        assert_eq!(existing.context_length, Some(200_000));
    }

    fn config() -> Config {
        toml::from_str(
            r#"
            [[providers]]
            name = "a"
            format = "openai"
            base_url = "http://localhost:1/v1"
            cost_per_1m_tokens = 3.0
            quality = 80

            [[providers]]
            name = "b"
            format = "openai"
            base_url = "http://localhost:2/v1"
            cost_per_1m_tokens = 4.0
            quality = 80

            [[routers]]
            type = "price"

            [[routers]]
            type = "fallback"
            "#,
        )
        .unwrap()
    }

    fn info(prompt: f64, completion: f64) -> ModelInfo {
        ModelInfo {
            input_modalities: None,
            output_modalities: None,
            capabilities: Vec::new(),
            family: None,
            id: "openai/gpt-4o".into(),
            context_length: Some(128_000),
            prompt_cost_per_1m: Some(prompt),
            completion_cost_per_1m: Some(completion),
        }
    }

    #[test]
    fn discovered_model_price_overrides_provider_cost() {
        let mut router = ModelRouter::from_config(&config()).unwrap();
        // Provider "a" is configured cheaper (3.0) than "b" (4.0), but for
        // this model discovery says "a" actually costs more: blend (3*10+20)/4 = 12.5.
        router.model_info.insert(("a".into(), "openai/gpt-4o".into()), info(10.0, 20.0));
        let (provider, _) = router.resolve("openai/gpt-4o", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "b");

        // Now "a" is cheap for this model: blend (3*0.5+1.0)/4 = 0.625.
        router.model_info.insert(("a".into(), "openai/gpt-4o".into()), info(0.5, 1.0));
        let (provider, _) = router.resolve("openai/gpt-4o", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "a");
    }

    #[test]
    fn model_without_discovered_pricing_uses_provider_cost() {
        let mut router = ModelRouter::from_config(&config()).unwrap();
        router.model_info.insert(
            ("a".into(), "other/model".into()),
            ModelInfo {
                input_modalities: None,
                output_modalities: None,
                capabilities: Vec::new(),
                family: None,
                id: "other/model".into(),
                context_length: None,
                prompt_cost_per_1m: None,
                completion_cost_per_1m: None,
            },
        );
        // No usable price for this model on "a", so its configured 3.0 applies.
        let (provider, _) = router.resolve("other/model", &[], &[], &[]).unwrap();
        assert_eq!(provider.name, "a");
    }
}

#[cfg(test)]
mod pricing_file_tests {
    use super::*;

    #[test]
    fn parses_scraper_output_and_ignores_metadata() {
        let text = r#"{
            "source": "https://example.test/pricing",
            "fetched_at": "2026-11-19T00:00:00Z",
            "models": {
                "claude-opus-5-5": {"prompt": 4.0, "completion": 20.0},
                "claude-haiku-5-5": {"prompt": 0.1, "completion": 0.5}
            }
        }"#;
        let mut models = parse_pricing_json(text).unwrap();
        models.sort_by(|a, b| a.id.cmp(&b.id));
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "claude-haiku-5-5");
        assert_eq!(models[0].prompt_cost_per_1m, Some(0.1));
        assert_eq!(models[1].completion_cost_per_1m, Some(20.0));
        assert_eq!(models[1].context_length, None);
    }

    #[test]
    fn rejects_files_without_models() {
        assert!(parse_pricing_json(r#"{"source": "x"}"#).is_err());
    }
}

#[cfg(test)]
mod unreported_priced_models_tests {
    use super::*;

    fn entry(provider: &str, model: &str) -> ((String, String), ModelInfo) {
        (
            (provider.to_string(), model.to_string()),
            ModelInfo {
                input_modalities: None,
                output_modalities: None,
                capabilities: Vec::new(),
                family: None,
                id: model.to_string(),
                context_length: None,
                prompt_cost_per_1m: Some(1.0),
                completion_cost_per_1m: Some(2.0),
            },
        )
    }

    #[test]
    fn flags_only_this_providers_priced_models_that_discovery_missed() {
        let model_info: HashMap<_, _> =
            [entry("anthropic", "claude-opus-5-5"), entry("anthropic", "claude-retired-9"), entry("openai", "gpt-5")]
                .into_iter()
                .collect();
        let discovered: HashSet<String> = ["claude-opus-5-5".to_string()].into_iter().collect();
        assert_eq!(unreported_priced_models("anthropic", &model_info, &discovered), vec!["claude-retired-9"]);
        assert_eq!(unreported_priced_models("openai", &model_info, &discovered), vec!["gpt-5"]);
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;

    #[test]
    fn strips_only_a_trailing_eight_digit_date() {
        assert_eq!(alias_of("claude-opus-4-5-20251101"), "claude-opus-4-5");
        assert_eq!(alias_of("claude-opus-4-5"), "claude-opus-4-5");
        assert_eq!(alias_of("gpt-5.4-mini"), "gpt-5.4-mini");
        assert_eq!(alias_of("model-2025"), "model-2025");
    }

    #[test]
    fn dated_snapshot_counts_as_reported_for_its_alias() {
        let model_info: HashMap<_, _> = [(
            ("anthropic".to_string(), "claude-haiku-4-5".to_string()),
            ModelInfo {
                input_modalities: None,
                output_modalities: None,
                capabilities: Vec::new(),
                family: None,
                id: "claude-haiku-4-5".into(),
                context_length: None,
                prompt_cost_per_1m: Some(1.0),
                completion_cost_per_1m: Some(5.0),
            },
        )]
        .into_iter()
        .collect();
        let discovered: HashSet<String> = ["claude-haiku-4-5-20251001".to_string()].into_iter().collect();
        assert!(unreported_priced_models("anthropic", &model_info, &discovered).is_empty());
    }
}
