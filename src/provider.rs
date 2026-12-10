//! A configured upstream LLM backend, and the logic to call it.

use anyhow::{Context, bail};
use bytes::Bytes;
use reqwest::{Client, Method, RequestBuilder};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

use std::time::{Duration, Instant};

use crate::canonical::{ChatRequest, ChatResponse, StreamEvent};
use crate::config::{ComfyConfig, ProviderConfig, ProviderFormat};
use crate::formats::{anthropic, comfy, google, ollama, openai};
use crate::propagation::SendTraced;

/// A stream of canonical [`StreamEvent`]s from an upstream provider,
/// format-agnostic so the caller can render it into whichever wire format
/// the client actually needs (OpenAI/Anthropic/Responses SSE) — see
/// `server::dispatch_stream` and each format's `render_stream`.
pub type ChunkStream = ReceiverStream<anyhow::Result<StreamEvent>>;

/// A non-2xx reply from an upstream chat call, kept as a typed error so
/// `server::ApiError::Upstream` can downcast it and pass the provider's
/// original status code and error body through to the client instead of
/// wrapping everything in a generic 502.
#[derive(Debug)]
pub struct ProviderHttpError {
    pub provider: String,
    pub status: u16,
    pub body: String,
}

impl std::fmt::Display for ProviderHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "provider '{}' returned {}: {}", self.provider, self.status, self.body)
    }
}

impl std::error::Error for ProviderHttpError {}

/// Client request headers forwarded verbatim to OpenAI-format upstreams
/// (numes/OpenRouter) for compatibility: `X-Session-Id` (keeps a thread pinned
/// to the same endpoint/cache), `HTTP-Referer` (app attribution), `X-Request-Id`
/// (client correlation id) and `X-OpenRouter-Metadata` (opt-in response
/// metadata). Built from an allowlist in `server::forwarded_headers`, so
/// arbitrary client headers never leak upstream. Empty for Anthropic/Ollama
/// calls, which don't use these headers.
#[derive(Clone, Debug, Default)]
pub struct ForwardHeaders(pub Vec<(String, String)>);

impl ForwardHeaders {
    fn apply(&self, mut rb: RequestBuilder) -> RequestBuilder {
        for (name, value) in &self.0 {
            rb = rb.header(name.as_str(), value.as_str());
        }
        rb
    }
}

/// The raw upstream reply from [`Provider::proxy`]: status, `Content-Type`
/// (preserved so binary audio and JSON pass back faithfully) and the body
/// bytes, returned unparsed.
pub struct ProxyResponse {
    pub status: u16,
    pub content_type: Option<String>,
    pub body: Bytes,
}

/// One model a provider reports, as discovered at startup. Pricing and
/// context length are only present when the provider reports them
/// (OpenRouter does; plain OpenAI and Ollama don't). Prices are converted
/// to USD per 1M tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub context_length: Option<u64>,
    pub prompt_cost_per_1m: Option<f64>,
    pub completion_cost_per_1m: Option<f64>,
    /// Input types the model accepts, e.g. `["text", "image"]`. Reported by
    /// OpenRouter; `None` when the provider doesn't say.
    pub input_modalities: Option<Vec<String>>,
    /// Output types the model can produce, e.g. `["text"]` or `["image"]`.
    /// Reported by OpenRouter-style providers (numes); `None` when unknown.
    /// A model whose output_modalities contains `"image"` can serve `/images`.
    pub output_modalities: Option<Vec<String>>,
    /// Capability tags derived from the provider's reported
    /// `supported_parameters` and input modalities (e.g. `"tools"`,
    /// `"reasoning"`, `"structured_outputs"`, `"vision"`). Empty when the
    /// provider doesn't report parameters (plain OpenAI, Ollama). Folded into
    /// the router's per-model capabilities at discovery, alongside any Ollama
    /// `/api/show` capabilities and config-declared labels.
    pub capabilities: Vec<String>,
    /// The family the provider says the model belongs to, e.g. `"llama"`.
    /// Only Ollama-format providers report one (`/api/show`).
    pub family: Option<String>,
}

/// What an Ollama-format server's `POST /api/show` says about one model.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShownModel {
    /// Its capability tags, plus any inferred from its name (see
    /// [`ollama::implicit_capabilities`]).
    pub capabilities: Vec<String>,
    pub family: Option<String>,
    /// The context window it was trained for, in tokens.
    pub context_length: Option<u64>,
    /// Input and output modalities its tags imply (see [`ollama::modalities`]).
    pub modalities: Option<(Vec<String>, Vec<String>)>,
}

/// Maps a model's reported `supported_parameters` (and input modalities) to
/// capability tags the router filters on. `tools`/`tool_choice` → `"tools"`;
/// `reasoning` → `"reasoning"`; `structured_outputs`/`response_format` →
/// `"structured_outputs"`; an `image` input modality → `"vision"`.
pub(crate) fn capabilities_from_params(params: &[String], input_modalities: &Option<Vec<String>>) -> Vec<String> {
    let has = |p: &str| params.iter().any(|x| x == p);
    let mut caps = Vec::new();
    if has("tools") || has("tool_choice") {
        caps.push("tools".to_string());
    }
    if has("reasoning") {
        caps.push("reasoning".to_string());
    }
    if has("structured_outputs") || has("response_format") {
        caps.push("structured_outputs".to_string());
    }
    if input_modalities.as_ref().is_some_and(|m| m.iter().any(|x| x == "image")) {
        caps.push("vision".to_string());
    }
    caps
}

/// Parses an OpenAI-style `GET /models` body. Per-token price strings are
/// converted to USD per 1M tokens; unparseable or negative prices (OpenRouter
/// uses `-1` for "varies") are treated as unknown.
pub(crate) fn openai_models_from_json(text: &str) -> anyhow::Result<Vec<ModelInfo>> {
    let parsed: openai::ModelsResponse = serde_json::from_str(text)?;
    let per_1m = |v: &Option<String>| -> Option<f64> {
        let x: f64 = v.as_deref()?.trim().parse().ok()?;
        (x >= 0.0).then_some(x * 1_000_000.0)
    };
    Ok(parsed
        .data
        .into_iter()
        .map(|m| {
            let input_modalities = m.architecture.as_ref().and_then(|a| a.input_modalities.clone());
            let capabilities =
                capabilities_from_params(m.supported_parameters.as_deref().unwrap_or(&[]), &input_modalities);
            ModelInfo {
                prompt_cost_per_1m: per_1m(&m.pricing.as_ref().and_then(|p| p.prompt.clone())),
                completion_cost_per_1m: per_1m(&m.pricing.as_ref().and_then(|p| p.completion.clone())),
                context_length: m.context_length,
                output_modalities: m.architecture.and_then(|a| a.output_modalities),
                input_modalities,
                capabilities,
                family: None,
                id: m.id,
            }
        })
        .collect())
}

/// Percent-encodes a query-parameter value, escaping everything but the
/// unreserved set (`A-Z a-z 0-9 - . _ ~`). Used for ComfyUI `/view` params.
fn encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub struct Provider {
    pub name: String,
    pub format: ProviderFormat,
    base_url: String,
    api_key_env: Option<String>,
    /// ComfyUI settings for a `format = "comfy"` provider; `None` otherwise.
    comfy: Option<ComfyConfig>,
    /// Rate-limit budgets and what the upstream reports (see [`crate::ratelimit`]).
    limits: std::sync::Arc<crate::ratelimit::Limiter>,
}

impl Provider {
    pub fn from_config(config: &ProviderConfig) -> Self {
        Provider {
            name: config.name.clone(),
            format: config.format,
            base_url: config.base_url.trim_end_matches('/').to_string(),
            api_key_env: config.api_key_env.clone(),
            comfy: config.comfy.clone(),
            limits: std::sync::Arc::new(crate::ratelimit::Limiter::new(&config.name, config.rate_limit.clone())),
        }
    }

    pub fn limits(&self) -> &crate::ratelimit::Limiter {
        &self.limits
    }

    /// The model ids a `format = "comfy"` provider serves (its configured
    /// `models`), for discovery; empty for every other format.
    pub fn comfy_models(&self) -> Vec<String> {
        self.comfy.as_ref().map(|c| c.models.clone()).unwrap_or_default()
    }

    /// Resolves the API key from the configured environment variable, if
    /// any. Deferred to call time so that providers with unset keys don't
    /// prevent the router from starting up if they're never used.
    fn api_key(&self) -> anyhow::Result<Option<String>> {
        match &self.api_key_env {
            Some(var) => {
                let key = std::env::var(var).with_context(|| {
                    format!("provider '{}' has api_key_env = \"{}\" but that variable is not set", self.name, var)
                })?;
                Ok(Some(key))
            }
            None => Ok(None),
        }
    }

    pub async fn send(&self, client: &Client, req: &ChatRequest, fwd: &ForwardHeaders) -> anyhow::Result<ChatResponse> {
        self.limits.note_request(&req.model);
        match self.format {
            ProviderFormat::OpenAi => self.send_openai(client, req, fwd).await,
            ProviderFormat::Anthropic => self.send_anthropic(client, req).await,
            ProviderFormat::Ollama => self.send_ollama(client, req).await,
            ProviderFormat::Google => self.send_google(client, req).await,
            ProviderFormat::Comfy => {
                bail!("provider '{}' is a comfy (image) provider and has no chat endpoint", self.name)
            }
        }
    }

    /// Opens a streaming connection to the upstream and returns a channel
    /// receiver that yields canonical [`StreamEvent`]s, translated from
    /// whichever format the upstream streams in. When the stream ends
    /// normally the last item is a [`StreamEvent::Done`]. On error an `Err`
    /// item is emitted instead.
    pub async fn send_streaming(
        &self,
        client: &Client,
        req: &ChatRequest,
        fwd: &ForwardHeaders,
    ) -> anyhow::Result<ChunkStream> {
        self.limits.note_request(&req.model);
        match self.format {
            ProviderFormat::OpenAi => self.stream_openai(client, req, fwd).await,
            ProviderFormat::Anthropic => self.stream_anthropic(client, req).await,
            ProviderFormat::Ollama => self.stream_ollama(client, req).await,
            ProviderFormat::Google => self.stream_google(client, req).await,
            ProviderFormat::Comfy => {
                bail!("provider '{}' is a comfy (image) provider and has no chat endpoint", self.name)
            }
        }
    }

    /// Parses the upstream's own OpenAI-shaped `text/event-stream` response
    /// into canonical [`StreamEvent`]s via [`openai::OpenAiStreamDecoder`].
    async fn stream_openai(
        &self,
        client: &Client,
        req: &ChatRequest,
        fwd: &ForwardHeaders,
    ) -> anyhow::Result<ChunkStream> {
        let body = openai::OpenAiChatRequest::from(req);
        let url = format!("{}/chat/completions", self.base_url);

        let mut rb = client.post(&url).json(&body);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }
        rb = fwd.apply(rb);

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "openai_stream"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        if !status.is_success() {
            let text = resp.text().await?;
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let name = self.name.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let mut decoder = openai::OpenAiStreamDecoder::default();
            let mut byte_stream = resp.bytes_stream();
            let mut buf = Vec::new();

            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        tx.send(Err(anyhow::anyhow!(e))).await.ok();
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);

                for line in drain_lines(&mut buf) {
                    // SSE allows `data:` with or without the space.
                    let Some(data) = line.strip_prefix("data:").map(str::trim_start) else { continue };
                    if data == "[DONE]" {
                        if let Some(done) = decoder.finish(true) {
                            tx.send(Ok(done)).await.ok();
                        }
                        return;
                    }

                    let chunk_resp: openai::OpenAiStreamChunk = match serde_json::from_str(data) {
                        Ok(r) => r,
                        Err(e) => {
                            tx.send(Err(anyhow::anyhow!("parsing OpenAI stream chunk: {e}"))).await.ok();
                            return;
                        }
                    };

                    for event in decoder.decode(chunk_resp) {
                        if tx.send(Ok(event)).await.is_err() {
                            return;
                        }
                    }
                }
            }

            // The connection closed without `[DONE]`: a stream that finished
            // (some servers never send `[DONE]`) still ends with `Done`; one
            // that was cut off mid-reply is an error, not a short success.
            let last = decoder
                .finish(false)
                .ok_or_else(|| anyhow::anyhow!("provider '{name}' ended its stream before finishing its reply"));
            tx.send(last).await.ok();
        });

        Ok(ReceiverStream::new(rx))
    }

    /// Parses the upstream's own Anthropic Messages `text/event-stream`
    /// response into canonical [`StreamEvent`]s via
    /// [`anthropic::AnthropicStreamDecoder`]. An upstream `error` event, or
    /// the upstream closing the connection before `message_stop`, ends the
    /// stream with an `Err`.
    async fn stream_anthropic(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChunkStream> {
        let resp = self
            .anthropic_post(client, req)?
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "anthropic_stream"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        if !status.is_success() {
            let text = resp.text().await?;
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let name = self.name.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let mut decoder = anthropic::AnthropicStreamDecoder::default();
            let mut byte_stream = resp.bytes_stream();
            let mut buf = Vec::new();

            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        tx.send(Err(anyhow::anyhow!(e))).await.ok();
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);

                for line in drain_lines(&mut buf) {
                    let events = match decoder.decode_line(&line) {
                        Ok(events) => events,
                        Err(e) => {
                            tx.send(Err(anyhow::anyhow!("provider '{name}': {e}"))).await.ok();
                            return;
                        }
                    };

                    for event in events {
                        let done = matches!(event, StreamEvent::Done { .. });
                        if tx.send(Ok(event)).await.is_err() || done {
                            return;
                        }
                    }
                }
            }

            tx.send(Err(anyhow::anyhow!("provider '{name}' ended its stream before message_stop"))).await.ok();
        });

        Ok(ReceiverStream::new(rx))
    }

    /// Translates Ollama's NDJSON streaming format into canonical
    /// [`StreamEvent`]s via [`ollama::OllamaStreamDecoder`], tool calls
    /// included. A stream that closes before its `"done": true` chunk ends
    /// with an `Err`.
    async fn stream_ollama(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChunkStream> {
        let body = ollama::OllamaChatRequest::from(req);
        let url = format!("{}/api/chat", self.base_url);

        let mut rb = client.post(&url).json(&body);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "ollama_stream"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        if !status.is_success() {
            let text = resp.text().await?;
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let (tx, rx) = tokio::sync::mpsc::channel(64);

        let name = self.name.clone();
        tokio::spawn(async move {
            let mut decoder = ollama::OllamaStreamDecoder::default();
            let mut byte_stream = resp.bytes_stream();
            let mut buf = Vec::new();

            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        tx.send(Err(anyhow::anyhow!(e))).await.ok();
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);

                for line in drain_lines(&mut buf) {
                    if line.is_empty() {
                        continue;
                    }

                    let chunk_resp: ollama::OllamaChatResponse = match serde_json::from_str(&line) {
                        Ok(r) => r,
                        Err(e) => {
                            tx.send(Err(anyhow::anyhow!("parsing Ollama chunk: {e}"))).await.ok();
                            return;
                        }
                    };

                    for event in decoder.decode(chunk_resp) {
                        if tx.send(Ok(event)).await.is_err() {
                            return;
                        }
                    }
                    if decoder.is_done() {
                        return;
                    }
                }
            }

            // Closed before the `"done": true` chunk: the reply was cut off.
            tx.send(Err(anyhow::anyhow!("provider '{name}' ended its stream before its final chunk"))).await.ok();
        });

        Ok(ReceiverStream::new(rx))
    }

    /// Shared helper for native Gemini `:generateContent` calls that return a
    /// raw [`google::GeminiResponse`] (image, transcription, speech), rather
    /// than a canonical [`ChatResponse`]. `kind` names the call for tracing.
    async fn post_generate(
        &self,
        client: &Client,
        model: &str,
        body: &google::GeminiRequest,
        kind: &'static str,
    ) -> anyhow::Result<google::GeminiResponse> {
        let key = self.api_key()?.ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key", self.name))?;
        let url = format!("{}/models/{}:generateContent", self.base_url, model);
        let resp = client
            .post(&url)
            .header("x-goog-api-key", &key)
            .json(body)
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = kind))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }
        serde_json::from_str(&text).with_context(|| format!("parsing {kind} response from provider '{}'", self.name))
    }

    /// Generates an image with a native Gemini model
    /// (`responseModalities: ["TEXT", "IMAGE"]`), returning the parsed response
    /// (the caller extracts images via [`google::GeminiResponse::images`]).
    /// Only valid for `format = "google"` providers.
    pub async fn generate_image_google(
        &self,
        client: &Client,
        model: &str,
        prompt: &str,
        reference_images: &[(String, String)],
    ) -> anyhow::Result<google::GeminiResponse> {
        self.post_generate(client, model, &google::GeminiRequest::image(prompt, reference_images), "google_image").await
    }

    /// Transcribes an audio clip with a native Gemini model (audio in, text
    /// out). `mime_type` is the clip's type (e.g. `audio/wav`). Only valid for
    /// `format = "google"` providers.
    pub async fn transcribe_google(
        &self,
        client: &Client,
        model: &str,
        mime_type: &str,
        audio_b64: &str,
        prompt: &str,
    ) -> anyhow::Result<google::GeminiResponse> {
        self.post_generate(
            client,
            model,
            &google::GeminiRequest::transcribe(mime_type, audio_b64, prompt),
            "google_transcribe",
        )
        .await
    }

    /// Synthesizes speech with a native Gemini TTS model
    /// (`responseModalities: ["AUDIO"]`); the reply carries audio as an
    /// inline-data part. Only valid for `format = "google"` providers.
    pub async fn speech_google(
        &self,
        client: &Client,
        model: &str,
        text: &str,
        voice: &str,
    ) -> anyhow::Result<google::GeminiResponse> {
        self.post_generate(client, model, &google::GeminiRequest::speech(text, voice), "google_speech").await
    }

    /// Renders an image on a `format = "comfy"` provider: submits the default
    /// txt2img graph to `POST /prompt`, polls `GET /history/{id}` until the run
    /// finishes (or `timeout_secs` elapses), and fetches each output via
    /// `GET /view`. Returns `(mime_type, base64)` pairs.
    pub async fn generate_image_comfy(&self, client: &Client, prompt: &str) -> anyhow::Result<Vec<(String, String)>> {
        use base64::Engine;
        let cfg = self
            .comfy
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("comfy provider '{}' is missing its [providers.comfy] config", self.name))?;
        let seed: u64 = rand::random();
        let graph = comfy::txt2img_graph(cfg, prompt, seed);
        let client_id = format!("router-{seed}");

        // 1. Submit the graph.
        let submit_url = format!("{}/prompt", self.base_url);
        let resp = client
            .post(&submit_url)
            .json(&serde_json::json!({"prompt": graph, "client_id": client_id}))
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "comfy_prompt"))
            .await
            .with_context(|| format!("submitting prompt to comfy provider '{}'", self.name))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }
        let submitted: comfy::PromptResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing comfy prompt reply from '{}': {text}", self.name))?;

        // 2. Poll history until the run appears (finished), bounded by timeout.
        let deadline = Instant::now() + Duration::from_secs(cfg.timeout_secs);
        let history_url = format!("{}/history/{}", self.base_url, submitted.prompt_id);
        let images = loop {
            if Instant::now() > deadline {
                bail!("comfy provider '{}' render timed out after {}s", self.name, cfg.timeout_secs);
            }
            tokio::time::sleep(Duration::from_millis(800)).await;
            let hist: serde_json::Value = client
                .get(&history_url)
                .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "comfy_history"))
                .await
                .with_context(|| format!("polling comfy history on '{}'", self.name))?
                .json()
                .await
                .with_context(|| format!("parsing comfy history on '{}'", self.name))?;
            if let Some(imgs) = comfy::images_from_history(&hist, &submitted.prompt_id) {
                break imgs;
            }
        };
        if images.is_empty() {
            bail!("comfy provider '{}' finished but produced no images (check the graph/checkpoint)", self.name);
        }

        // 3. Fetch each rendered image's bytes and base64-encode them.
        let mut out = Vec::new();
        for img in images {
            let view_url = format!(
                "{}/view?filename={}&subfolder={}&type={}",
                self.base_url,
                encode_query(&img.filename),
                encode_query(&img.subfolder),
                encode_query(&img.kind),
            );
            let bytes = client
                .get(&view_url)
                .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "comfy_view"))
                .await
                .with_context(|| format!("fetching comfy image from '{}'", self.name))?
                .bytes()
                .await?;
            out.push((
                comfy::mime_from_filename(&img.filename),
                base64::engine::general_purpose::STANDARD.encode(&bytes),
            ));
        }
        Ok(out)
    }

    /// Embeds `inputs` with a native Gemini embedding model via
    /// `{base_url}/models/{model}:batchEmbedContents`, returning one vector
    /// per input in order. Only valid for `format = "google"` providers.
    pub async fn embed_google(
        &self,
        client: &Client,
        model: &str,
        inputs: &[String],
        dimensions: Option<u32>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let key = self.api_key()?.ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key", self.name))?;
        let body = google::GeminiEmbedRequest::new(model, inputs, dimensions);
        let url = format!("{}/models/{}:batchEmbedContents", self.base_url, model);
        let resp = client
            .post(&url)
            .header("x-goog-api-key", &key)
            .json(&body)
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "google_embed"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }
        let parsed: google::GeminiEmbedResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing embed response from provider '{}'", self.name))?;
        Ok(parsed.embeddings.into_iter().map(|e| e.values).collect())
    }

    /// Lists the models this provider currently has available, for
    /// discovery at startup (see [`crate::router::ModelRouter::discover_models`]).
    /// `openai`-format providers use `GET {base_url}/models`, which also
    /// yields context length and pricing on OpenRouter; `ollama`-format
    /// providers use `GET /api/tags` (no pricing). `anthropic` providers
    /// return an empty list.
    pub async fn list_models(&self, client: &Client) -> anyhow::Result<Vec<ModelInfo>> {
        match self.format {
            ProviderFormat::OpenAi => {
                let text = self.get_text(client, "models", "list_models").await?;
                openai_models_from_json(&text)
                    .with_context(|| format!("parsing model list from provider '{}'", self.name))
            }
            ProviderFormat::Ollama => {
                let text = self.get_text(client, "api/tags", "list_models").await?;
                let parsed: ollama::OllamaTagsResponse = serde_json::from_str(&text)
                    .with_context(|| format!("parsing model list from provider '{}': {}", self.name, text))?;
                Ok(parsed
                    .models
                    .into_iter()
                    .map(|m| ModelInfo {
                        input_modalities: None,
                        output_modalities: None,
                        capabilities: Vec::new(),
                        family: None,
                        id: m.name,
                        context_length: None,
                        prompt_cost_per_1m: None,
                        completion_cost_per_1m: None,
                    })
                    .collect())
            }
            ProviderFormat::Anthropic => self.list_anthropic_models(client).await,
            ProviderFormat::Google => self.list_google_models(client).await,
            // Comfy "models" are the configured ids, so `/v1/images` can route
            // to this provider by name; they carry no pricing or capabilities.
            ProviderFormat::Comfy => Ok(self
                .comfy_models()
                .into_iter()
                .map(|id| ModelInfo {
                    id,
                    context_length: None,
                    prompt_cost_per_1m: None,
                    completion_cost_per_1m: None,
                    input_modalities: None,
                    output_modalities: Some(vec!["image".to_string()]),
                    capabilities: Vec::new(),
                    family: None,
                })
                .collect()),
        }
    }

    /// Lists Gemini models via native `GET {base_url}/models`, paging through
    /// `nextPageToken`. Gemini reports no pricing or modalities, so those are
    /// left to a `pricing_file` / `[model_capabilities]`; the input token
    /// limit becomes `context_length`, and image models get an `"image"`
    /// output modality so `/v1/images` can route to them (embedding models are
    /// skipped — they belong to `/v1/embeddings`, not chat discovery).
    async fn list_google_models(&self, client: &Client) -> anyhow::Result<Vec<ModelInfo>> {
        let key = self
            .api_key()?
            .ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key to list models", self.name))?;
        let mut out = Vec::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut url = format!("{}/models?pageSize=200", self.base_url);
            if let Some(token) = &page_token {
                url.push_str(&format!("&pageToken={token}"));
            }
            let resp = client
                .get(&url)
                .header("x-goog-api-key", &key)
                .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "list_models"))
                .await
                .with_context(|| format!("listing models for provider '{}'", self.name))?;
            let status = resp.status();
            let text = resp.text().await?;
            if !status.is_success() {
                bail!("provider '{}' returned {} listing models: {}", self.name, status, text);
            }
            let parsed: google::GeminiModelsResponse = serde_json::from_str(&text)
                .with_context(|| format!("parsing model list from provider '{}': {}", self.name, text))?;
            for m in &parsed.models {
                // Embedding models are included so `/v1/embeddings` can route to
                // them by name; they carry no chat capabilities, so chat routing
                // never auto-selects them (only an explicit request would).
                out.push(ModelInfo {
                    id: m.id(),
                    context_length: m.input_token_limit,
                    prompt_cost_per_1m: None,
                    completion_cost_per_1m: None,
                    input_modalities: None,
                    output_modalities: m.is_image_model().then(|| vec!["image".to_string()]),
                    capabilities: Vec::new(),
                    family: None,
                });
            }
            match parsed.next_page_token {
                Some(token) if !token.is_empty() => page_token = Some(token),
                _ => break,
            }
        }
        Ok(out)
    }

    /// Non-streaming native Gemini chat:
    /// `POST {base_url}/models/{model}:generateContent`.
    async fn send_google(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChatResponse> {
        let key = self.api_key()?.ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key", self.name))?;
        let body = google::GeminiRequest::from(req);
        let url = format!("{}/models/{}:generateContent", self.base_url, req.model);
        let resp = client
            .post(&url)
            .header("x-goog-api-key", &key)
            .json(&body)
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "google_generate"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }
        let parsed: google::GeminiResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing response from provider '{}': {}", self.name, text))?;
        let mut resp: ChatResponse = parsed.into();
        if resp.model.is_empty() {
            resp.model = req.model.clone();
        }
        Ok(resp)
    }

    /// Streaming native Gemini chat:
    /// `POST {base_url}/models/{model}:streamGenerateContent?alt=sse`, whose
    /// SSE chunks are reassembled by [`google::GeminiStreamDecoder`].
    async fn stream_google(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChunkStream> {
        let key = self.api_key()?.ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key", self.name))?;
        let body = google::GeminiRequest::from(req);
        let url = format!("{}/models/{}:streamGenerateContent?alt=sse", self.base_url, req.model);
        let resp = client
            .post(&url)
            .header("x-goog-api-key", &key)
            .json(&body)
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "google_stream"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        if !status.is_success() {
            let text = resp.text().await?;
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let name = self.name.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let mut decoder = google::GeminiStreamDecoder::default();
            let mut byte_stream = resp.bytes_stream();
            let mut buf = Vec::new();
            while let Some(chunk) = byte_stream.next().await {
                let bytes = match chunk {
                    Ok(b) => b,
                    Err(e) => {
                        tx.send(Err(anyhow::anyhow!(e))).await.ok();
                        return;
                    }
                };
                buf.extend_from_slice(&bytes);
                for line in drain_lines(&mut buf) {
                    let Some(data) = line.strip_prefix("data:").map(str::trim_start) else { continue };
                    let chunk_resp: google::GeminiResponse = match serde_json::from_str(data) {
                        Ok(r) => r,
                        Err(e) => {
                            tx.send(Err(anyhow::anyhow!("parsing Gemini stream chunk: {e}"))).await.ok();
                            return;
                        }
                    };
                    for event in decoder.decode(chunk_resp) {
                        let done = matches!(event, StreamEvent::Done { .. });
                        if tx.send(Ok(event)).await.is_err() || done {
                            return;
                        }
                    }
                }
            }

            // Closed before a `finishReason`: the reply was cut off.
            tx.send(Err(anyhow::anyhow!("provider '{name}' ended its stream before finishing its reply"))).await.ok();
        });
        Ok(ReceiverStream::new(rx))
    }

    /// Lists the models the Anthropic API reports, paging through
    /// `GET {base_url}/models` (`base_url` includes `/v1`, as for
    /// `/messages`). The API's default filter leaves out retired models.
    async fn list_anthropic_models(&self, client: &Client) -> anyhow::Result<Vec<ModelInfo>> {
        let key = self
            .api_key()?
            .ok_or_else(|| anyhow::anyhow!("provider '{}' needs an API key to list models", self.name))?;
        let base = format!("{}/models?limit=1000", self.base_url);
        let mut models = Vec::new();
        let mut after_id: Option<String> = None;
        loop {
            let url = match &after_id {
                // Model IDs are plain ASCII; refuse anything else rather than
                // building a URL that needs escaping.
                Some(cursor) if cursor.chars().all(|c| c.is_ascii_alphanumeric() || "-._".contains(c)) => {
                    format!("{base}&after_id={cursor}")
                }
                Some(cursor) => bail!("provider '{}' returned an unexpected pagination cursor: {cursor:?}", self.name),
                None => base.clone(),
            };
            let resp = client
                .get(&url)
                .header("x-api-key", &key)
                .header("anthropic-version", "2023-06-01")
                .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "list_models"))
                .await
                .with_context(|| format!("listing models for provider '{}'", self.name))?;
            let status = resp.status();
            let text = resp.text().await?;
            if !status.is_success() {
                bail!("provider '{}' returned {} listing models: {}", self.name, status, text);
            }
            let page: anthropic::ModelsPage = serde_json::from_str(&text)
                .with_context(|| format!("parsing model list from provider '{}': {}", self.name, text))?;
            models.extend(page.data.into_iter().map(|m| ModelInfo {
                input_modalities: None,
                output_modalities: None,
                capabilities: Vec::new(),
                family: None,
                id: m.id,
                context_length: None,
                prompt_cost_per_1m: None,
                completion_cost_per_1m: None,
            }));
            match (page.has_more, page.last_id) {
                (true, Some(cursor)) => after_id = Some(cursor),
                _ => break,
            }
        }
        Ok(models)
    }

    /// `GET {base_url}/{path}` with this provider's auth, returning the body
    /// text; non-2xx responses are errors.
    /// Checks this provider is up without spending tokens: a `GET` of its
    /// model list (`/models`, Ollama's `/api/tags`; one entry for Anthropic
    /// and Gemini) or, for ComfyUI, `/system_stats`. `Ok` if it answered
    /// with anything below 500 — a 401 or 404 still proves the server is up,
    /// and some OpenAI-compatible hosts don't serve `/models` at all; `Err`
    /// if it couldn't be reached, timed out, or answered 5xx.
    pub async fn probe(&self, client: &Client, timeout: std::time::Duration) -> Result<(), String> {
        let (path, auth) = match self.format {
            ProviderFormat::OpenAi => ("models", "bearer"),
            ProviderFormat::Ollama => ("api/tags", "bearer"),
            ProviderFormat::Anthropic => ("models?limit=1", "anthropic"),
            ProviderFormat::Google => ("models?pageSize=1", "google"),
            ProviderFormat::Comfy => ("system_stats", "none"),
        };
        let mut rb = client.get(format!("{}/{path}", self.base_url)).timeout(timeout);
        if let Ok(Some(key)) = self.api_key() {
            rb = match auth {
                "bearer" => rb.bearer_auth(key),
                "anthropic" => rb.header("x-api-key", key).header("anthropic-version", "2023-06-01"),
                "google" => rb.header("x-goog-api-key", key),
                _ => rb,
            };
        }
        match rb.send_traced(tracing::debug_span!("provider.probe", provider = %self.name)).await {
            Ok(resp) if resp.status().is_server_error() => Err(format!("probe answered {}", resp.status())),
            Ok(_) => Ok(()),
            Err(err) if err.is_timeout() => Err(format!("probe timed out after {}s", timeout.as_secs())),
            Err(err) => Err(format!("probe failed: {err}")),
        }
    }

    async fn get_text(&self, client: &Client, path: &str, kind: &'static str) -> anyhow::Result<String> {
        let url = format!("{}/{path}", self.base_url);
        let mut rb = client.get(&url);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }
        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind))
            .await
            .with_context(|| format!("listing models for provider '{}'", self.name))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            bail!("provider '{}' returned {} listing models: {}", self.name, status, text);
        }
        Ok(text)
    }

    /// Forwards a raw request to `{base_url}/{subpath}` and returns the
    /// upstream reply unparsed, bypassing the chat canonical pipeline. Used by
    /// the non-chat passthrough endpoints (`/embeddings`, `/images`,
    /// `/audio/speech`, `/audio/transcriptions`) whose payloads have no
    /// canonical representation. The body is forwarded byte-for-byte (so
    /// multipart uploads and binary audio survive), `content_type` sets the
    /// outbound `Content-Type`, and `fwd` carries the same compatibility
    /// headers as the chat path. Auth matches the provider's format: Bearer for
    /// openai/ollama, `x-api-key` for anthropic. A non-2xx reply is returned as
    /// [`ProviderHttpError`] so `server::ApiError::Upstream` passes the
    /// provider's own status and error envelope through verbatim.
    pub async fn proxy(
        &self,
        client: &Client,
        method: Method,
        subpath: &str,
        content_type: Option<&str>,
        body: Bytes,
        fwd: &ForwardHeaders,
    ) -> anyhow::Result<ProxyResponse> {
        let url = format!("{}/{subpath}", self.base_url);
        let mut rb = client.request(method, &url).body(body);
        if let Some(ct) = content_type {
            rb = rb.header(reqwest::header::CONTENT_TYPE, ct);
        }
        match self.format {
            ProviderFormat::OpenAi | ProviderFormat::Ollama => {
                if let Some(key) = self.api_key()? {
                    rb = rb.bearer_auth(key);
                }
            }
            ProviderFormat::Anthropic => {
                rb = rb.header("anthropic-version", "2023-06-01");
                if let Some(key) = self.api_key()? {
                    rb = rb.header("x-api-key", key);
                }
            }
            ProviderFormat::Google => {
                if let Some(key) = self.api_key()? {
                    rb = rb.header("x-goog-api-key", key);
                }
            }
            // ComfyUI has no auth and is never reached through `proxy` (image
            // requests go via `generate_image_comfy`); kept for exhaustiveness.
            ProviderFormat::Comfy => {}
        }
        rb = fwd.apply(rb);

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "proxy"))
            .await
            .with_context(|| format!("proxying '{subpath}' to provider '{}'", self.name))?;
        let status = resp.status();
        let content_type =
            resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(|s| s.to_string());
        let bytes = resp.bytes().await?;
        if !status.is_success() {
            let body = String::from_utf8_lossy(&bytes).into_owned();
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body }.into());
        }
        Ok(ProxyResponse { status: status.as_u16(), content_type, body: bytes })
    }

    /// What `model` reports via `POST /api/show`: its capabilities (e.g.
    /// `"vision"`, `"tools"`, plus any inferred from its name/family that
    /// Ollama doesn't explicitly tag, like `"coding"` — see
    /// [`ollama::implicit_capabilities`]), family, trained context window and
    /// the modalities its tags imply. Only `ollama`-format providers support
    /// this; others return an empty [`ShownModel`].
    pub async fn show_model(&self, client: &Client, model: &str) -> anyhow::Result<ShownModel> {
        if self.format != ProviderFormat::Ollama {
            return Ok(ShownModel::default());
        }

        let url = format!("{}/api/show", self.base_url);
        let body = ollama::OllamaShowRequest { model: model.to_string() };
        let mut rb = client.post(&url).json(&body);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "show_model"))
            .await
            .with_context(|| format!("fetching capabilities for model '{model}' on provider '{}'", self.name))?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            bail!("provider '{}' returned {} fetching capabilities for '{model}': {}", self.name, status, text);
        }

        let parsed: ollama::OllamaShowResponse = serde_json::from_str(&text).with_context(|| {
            format!("parsing capabilities for model '{model}' from provider '{}': {}", self.name, text)
        })?;

        let mut capabilities = parsed.capabilities.clone();
        capabilities.extend(ollama::implicit_capabilities(model, &parsed.details.family));
        Ok(ShownModel {
            capabilities,
            family: parsed.family(),
            context_length: parsed.context_length(),
            modalities: ollama::modalities(&parsed.capabilities),
        })
    }

    async fn send_openai(
        &self,
        client: &Client,
        req: &ChatRequest,
        fwd: &ForwardHeaders,
    ) -> anyhow::Result<ChatResponse> {
        let body = openai::OpenAiChatRequest::from(req);
        let url = format!("{}/chat/completions", self.base_url);

        let mut rb = client.post(&url).json(&body);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }
        rb = fwd.apply(rb);

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "openai_chat"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let parsed: openai::OpenAiChatResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing response from provider '{}': {}", self.name, text))?;
        Ok(parsed.into())
    }

    /// `POST {base_url}/messages` with Anthropic's version, beta and auth
    /// headers. Shared by [`Self::send_anthropic`] and
    /// [`Self::stream_anthropic`], which differ only in `req.stream` (carried
    /// in the body).
    fn anthropic_post(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<RequestBuilder> {
        let body = anthropic::AnthropicMessagesRequest::from(req);
        let url = format!("{}/messages", self.base_url);

        let mut rb = client.post(&url).header("anthropic-version", "2023-06-01").json(&body);
        if let Some(beta) = anthropic_beta_header(req) {
            rb = rb.header("anthropic-beta", beta);
        }
        if let Some(key) = self.api_key()? {
            rb = rb.header("x-api-key", key);
        }
        Ok(rb)
    }

    async fn send_anthropic(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChatResponse> {
        let resp = self
            .anthropic_post(client, req)?
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "anthropic_messages"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let parsed: anthropic::AnthropicMessagesResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing response from provider '{}': {}", self.name, text))?;
        Ok(parsed.into())
    }

    async fn send_ollama(&self, client: &Client, req: &ChatRequest) -> anyhow::Result<ChatResponse> {
        let body = ollama::OllamaChatRequest::from(req);
        let url = format!("{}/api/chat", self.base_url);

        let mut rb = client.post(&url).json(&body);
        if let Some(key) = self.api_key()? {
            rb = rb.bearer_auth(key);
        }

        let resp = rb
            .send_traced(tracing::info_span!("provider.http", provider = %self.name, kind = "ollama_chat"))
            .await
            .with_context(|| format!("calling provider '{}'", self.name))?;
        let status = resp.status();
        self.limits.observe(&req.model, status.as_u16(), resp.headers());
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderHttpError { provider: self.name.clone(), status: status.as_u16(), body: text }.into());
        }

        let parsed: ollama::OllamaChatResponse = serde_json::from_str(&text)
            .with_context(|| format!("parsing response from provider '{}': {}", self.name, text))?;
        Ok(parsed.into())
    }
}

/// `anthropic-beta` header value(s) required to forward `req`'s Anthropic-only
/// fields, or `None` if the request uses no beta features. Currently only
/// `task_budget` is beta-gated — `thinking`/`effort` need no header.
fn anthropic_beta_header(req: &ChatRequest) -> Option<&'static str> {
    if req.task_budget.is_some() { Some("task-budgets-2026-03-13") } else { None }
}

/// Removes every complete `\n`-terminated line from the front of `buf` and
/// returns them trimmed. A line is only decoded as UTF-8 once it's complete,
/// so a multi-byte character split across two network chunks survives
/// intact.
fn drain_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
        let line: Vec<u8> = buf.drain(..=nl).collect();
        lines.push(String::from_utf8_lossy(&line).trim().to_owned());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn drain_lines_keeps_partial_utf8_buffered_across_chunks() {
        let mut buf = Vec::new();
        let full = "data: {\"text\":\"héllo\"}\n".as_bytes();
        // Split mid-way through the two-byte 'é'.
        let split = full.iter().position(|&b| b == 0xc3).unwrap() + 1;

        buf.extend_from_slice(&full[..split]);
        assert!(drain_lines(&mut buf).is_empty());

        buf.extend_from_slice(&full[split..]);
        assert_eq!(drain_lines(&mut buf), vec!["data: {\"text\":\"héllo\"}".to_string()]);
        assert!(buf.is_empty());
    }

    #[test]
    fn drain_lines_returns_multiple_lines_and_leaves_trailing_partial() {
        let mut buf = b"line one\nline two\npart".to_vec();
        assert_eq!(drain_lines(&mut buf), vec!["line one".to_string(), "line two".to_string()]);
        assert_eq!(buf, b"part".to_vec());
    }

    fn request(task_budget: Option<serde_json::Value>) -> ChatRequest {
        ChatRequest {
            model: "claude-opus-4-8".to_string(),
            system: None,
            messages: Vec::new(),
            max_tokens: Some(1024),
            temperature: None,
            top_p: None,
            seed: None,
            stop: Vec::new(),
            thinking: None,
            effort: None,
            task_budget,
            output_schema: None,
            tools: Vec::new(),
            stream: false,
            plugins: Vec::new(),
            forced_provider: None,
            tags: Vec::new(),
            routes: Vec::new(),
        }
    }

    #[test]
    fn no_beta_header_without_task_budget() {
        assert_eq!(anthropic_beta_header(&request(None)), None);
    }

    #[test]
    fn task_budget_requires_beta_header() {
        let req = request(Some(json!({"type": "tokens", "total": 64000})));
        assert_eq!(anthropic_beta_header(&req), Some("task-budgets-2026-03-13"));
    }

    #[test]
    fn drain_lines_keeps_partial_line_and_split_multibyte_char_buffered() {
        let sun = "☀".as_bytes();
        let mut buf = b"data: one\r\ndata: t".to_vec();
        buf.extend_from_slice(&sun[..1]);

        assert_eq!(drain_lines(&mut buf), vec!["data: one".to_string()]);

        buf.extend_from_slice(&sun[1..]);
        buf.extend_from_slice(b"wo\n\n");
        assert_eq!(drain_lines(&mut buf), vec!["data: t☀wo".to_string(), String::new()]);
        assert!(buf.is_empty());
    }

    #[test]
    fn stream_flag_flows_into_every_outbound_format() {
        let mut req = request(None);
        req.stream = true;

        assert!(openai::OpenAiChatRequest::from(&req).stream);
        assert!(anthropic::AnthropicMessagesRequest::from(&req).stream);
        assert!(ollama::OllamaChatRequest::from(&req).stream);
    }

    #[test]
    fn stream_false_flows_into_every_outbound_format() {
        let req = request(None);

        assert!(!openai::OpenAiChatRequest::from(&req).stream);
        assert!(!anthropic::AnthropicMessagesRequest::from(&req).stream);
        assert!(!ollama::OllamaChatRequest::from(&req).stream);
    }
}

#[cfg(test)]
mod model_list_tests {
    use super::*;

    #[test]
    fn parses_openrouter_models_with_pricing_and_context() {
        let body = r#"{"data":[
            {"id":"openai/gpt-4o","context_length":128000,
             "pricing":{"prompt":"0.0000025","completion":"0.00001"}},
            {"id":"openrouter/auto","context_length":2000000,
             "pricing":{"prompt":"-1","completion":"-1"}}
        ]}"#;
        let models = openai_models_from_json(body).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "openai/gpt-4o");
        assert_eq!(models[0].context_length, Some(128000));
        assert!((models[0].prompt_cost_per_1m.unwrap() - 2.5).abs() < 1e-9);
        assert!((models[0].completion_cost_per_1m.unwrap() - 10.0).abs() < 1e-9);
        // Negative prices mean "varies": unknown, not a negative cost.
        assert_eq!(models[1].prompt_cost_per_1m, None);
        assert_eq!(models[1].completion_cost_per_1m, None);
    }

    #[test]
    fn openrouter_input_modalities_are_kept() {
        let body = r#"{"data":[{"id":"openai/gpt-4o","architecture":{"input_modalities":["text","image","file"]}},{"id":"x/plain"}]}"#;
        let models = openai_models_from_json(body).unwrap();
        assert_eq!(models[0].input_modalities, Some(vec!["text".into(), "image".into(), "file".into()]));
        assert_eq!(models[1].input_modalities, None);
    }

    #[test]
    fn numes_output_modalities_are_kept() {
        // numes reports both input and output modalities on `architecture`.
        let body = r#"{"data":[
            {"id":"a/img","architecture":{"input_modalities":["text"],"output_modalities":["image"]}},
            {"id":"b/txt","architecture":{"input_modalities":["text"],"output_modalities":["text"]}},
            {"id":"c/plain"}
        ]}"#;
        let models = openai_models_from_json(body).unwrap();
        assert_eq!(models[0].output_modalities, Some(vec!["image".into()]));
        assert_eq!(models[1].output_modalities, Some(vec!["text".into()]));
        assert_eq!(models[2].output_modalities, None);
    }

    #[test]
    fn capabilities_are_derived_from_supported_parameters() {
        let body = r#"{"data":[{
            "id":"a/tooluser",
            "architecture":{"input_modalities":["text","image"]},
            "supported_parameters":["tools","tool_choice","reasoning","structured_outputs","temperature"]
        }]}"#;
        let models = openai_models_from_json(body).unwrap();
        let caps = &models[0].capabilities;
        assert!(caps.contains(&"tools".to_string()));
        assert!(caps.contains(&"reasoning".to_string()));
        assert!(caps.contains(&"structured_outputs".to_string()));
        assert!(caps.contains(&"vision".to_string())); // from image input modality
    }

    #[test]
    fn no_capabilities_when_params_absent() {
        let caps = capabilities_from_params(&[], &None);
        assert!(caps.is_empty());
        // response_format alone still implies structured_outputs
        assert_eq!(capabilities_from_params(&["response_format".to_string()], &None), vec!["structured_outputs"]);
    }

    #[test]
    fn plain_openai_models_have_only_ids() {
        let body = r#"{"object":"list","data":[{"id":"gpt-4o","object":"model"}]}"#;
        let models = openai_models_from_json(body).unwrap();
        assert_eq!(
            models,
            vec![ModelInfo {
                input_modalities: None,
                output_modalities: None,
                capabilities: Vec::new(),
                family: None,
                id: "gpt-4o".into(),
                context_length: None,
                prompt_cost_per_1m: None,
                completion_cost_per_1m: None,
            }]
        );
    }

    #[test]
    fn rejects_bodies_without_data() {
        assert!(openai_models_from_json(r#"{"error":"nope"}"#).is_err());
    }
}

#[cfg(test)]
mod anthropic_models_tests {
    use crate::formats::anthropic::ModelsPage;

    #[test]
    fn parses_a_models_page_with_cursor() {
        let body = r#"{
            "data": [
                {"type": "model", "id": "claude-opus-5-5", "display_name": "Claude Opus 5.5", "lifecycle": "active"},
                {"type": "model", "id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5", "lifecycle": "active"}
            ],
            "first_id": "claude-opus-5-5",
            "has_more": true,
            "last_id": "claude-haiku-5-5"
        }"#;
        let page: ModelsPage = serde_json::from_str(body).unwrap();
        assert_eq!(
            page.data.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["claude-opus-5-5", "claude-haiku-5-5"]
        );
        assert!(page.has_more);
        assert_eq!(page.last_id.as_deref(), Some("claude-haiku-5-5"));
    }

    #[test]
    fn last_page_has_no_cursor_to_follow() {
        let page: ModelsPage = serde_json::from_str(r#"{"data": [], "has_more": false, "last_id": null}"#).unwrap();
        assert!(!page.has_more);
        assert!(page.last_id.is_none());
    }
}
