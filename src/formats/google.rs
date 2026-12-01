//! Wire types for Google's Gemini **native** API (`:generateContent` and
//! `:streamGenerateContent`), and conversions to/from the
//! [`canonical`](crate::canonical) representation.
//!
//! Unlike `openai.rs`, this is not an OpenAI-compatible shim: Gemini models
//! everything through `generateContent` (chat, vision, tool use, image
//! output, audio) with its own `contents`/`parts` shape, `systemInstruction`,
//! `generationConfig`, and `x-goog-api-key` auth. This module owns that
//! translation so the rest of the router can treat a `format = "google"`
//! provider like any other.
//!
//! Role mapping: canonical [`Role::User`] -> `"user"`, [`Role::Assistant`] ->
//! `"model"`. Gemini tool calls carry no id, so a call's canonical id is set
//! to the **function name** on the way out; a later
//! [`ContentPart::ToolResult`] recovers the name from that id to build the
//! `functionResponse` (Gemini matches results to calls by name, not id).

use bytes::Bytes;
use futures_core::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;

use crate::canonical::{
    ChatRequest, ChatResponse, ContentPart, Message, Role, StopReason, StreamEvent, ToolCall, Usage,
};

// ── request ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiRequest {
    pub contents: Vec<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<GeminiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_config: Option<GenerationConfig>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<GeminiTool>,
}

/// One turn (`role` + `parts`). `role` is `"user"` or `"model"`; it is left
/// unset on a `systemInstruction`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeminiContent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default)]
    pub parts: Vec<GeminiPart>,
}

/// A single part. Gemini parts are objects with exactly one populated key;
/// modelling them as a struct of options (rather than an enum) deserializes
/// provider replies leniently and lets a part also carry `thought`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiPart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<GeminiBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_call: Option<GeminiFunctionCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function_response: Option<GeminiFunctionResponse>,
    /// `true` on a reasoning/thinking part the model emits; such parts are
    /// not surfaced as answer text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought: Option<bool>,
}

/// Inline base64 media (`mimeType` + `data`), used for image/audio input and
/// for image output the model returns.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiBlob {
    pub mime_type: String,
    pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiFunctionCall {
    pub name: String,
    #[serde(default)]
    pub args: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiFunctionResponse {
    pub name: String,
    pub response: serde_json::Value,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    /// `"application/json"` when structured output is requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    /// JSON Schema the reply must satisfy (structured outputs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_json_schema: Option<serde_json::Value>,
    /// e.g. `["TEXT"]`, `["TEXT", "IMAGE"]`, `["AUDIO"]`; set by the image and
    /// speech paths.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_modalities: Option<Vec<String>>,
    /// Reasoning control, mapped from the canonical `effort` level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_config: Option<ThinkingConfig>,
    /// Text-to-speech voice config (`{"voiceConfig": {...}}`), set by the
    /// speech path. Kept as an opaque value since the router doesn't inspect it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_config: Option<serde_json::Value>,
}

/// Gemini's reasoning budget. `thinking_budget` is a token count: `0` turns
/// thinking off (on models that allow it), `-1` lets the model decide
/// ("dynamic"), and a positive value caps it.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingConfig {
    pub thinking_budget: i32,
}

/// Maps a canonical `effort` level (`"none"`..`"max"`) to a Gemini
/// `thinkingBudget`. Unknown values fall back to `-1` (let the model decide).
fn thinking_config_from_effort(effort: Option<&str>) -> Option<ThinkingConfig> {
    let budget = match effort? {
        "none" | "minimal" => 0,
        "low" => 1024,
        "medium" => 8192,
        "high" => 24576,
        "xhigh" | "max" => 32768,
        _ => -1,
    };
    Some(ThinkingConfig { thinking_budget: budget })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiTool {
    pub function_declarations: Vec<GeminiFunctionDeclaration>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GeminiFunctionDeclaration {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: serde_json::Value,
}

/// `"wav"`/`"mp3"` (the canonical audio `format`) -> a proper MIME type for
/// Gemini's `inlineData`.
fn audio_mime(format: &str) -> String {
    match format {
        "mp3" => "audio/mpeg".to_string(),
        other => format!("audio/{other}"),
    }
}

/// Builds the `parts` for one canonical message. A `ToolResult`'s
/// `tool_use_id` is the function name (see module docs); its text content is
/// wrapped as `{"output": ...}` unless it already parses as a JSON object.
fn parts_from_message(msg: &Message) -> Vec<GeminiPart> {
    msg.content
        .iter()
        .map(|part| match part {
            ContentPart::Text { text } => GeminiPart { text: Some(text.clone()), ..Default::default() },
            ContentPart::Image { media_type, data } => GeminiPart {
                inline_data: Some(GeminiBlob { mime_type: media_type.clone(), data: data.clone() }),
                ..Default::default()
            },
            ContentPart::Audio { format, data } => GeminiPart {
                inline_data: Some(GeminiBlob { mime_type: audio_mime(format), data: data.clone() }),
                ..Default::default()
            },
            ContentPart::ToolUse { name, input, .. } => GeminiPart {
                function_call: Some(GeminiFunctionCall { name: name.clone(), args: input.clone() }),
                ..Default::default()
            },
            ContentPart::ToolResult { tool_use_id, content } => {
                let response = match serde_json::from_str::<serde_json::Value>(content) {
                    Ok(v @ serde_json::Value::Object(_)) => v,
                    _ => json!({ "output": content }),
                };
                GeminiPart {
                    function_response: Some(GeminiFunctionResponse { name: tool_use_id.clone(), response }),
                    ..Default::default()
                }
            }
        })
        .collect()
}

impl GeminiRequest {
    /// Builds an image-generation request: the prompt as a single user text
    /// part, with `responseModalities` set so the model returns image parts.
    /// `reference_images` are `(mime_type, base64)` inputs the model edits or
    /// is guided by.
    pub fn image(prompt: &str, reference_images: &[(String, String)]) -> Self {
        let mut parts = vec![GeminiPart { text: Some(prompt.to_string()), ..Default::default() }];
        for (mime_type, data) in reference_images {
            parts.push(GeminiPart {
                inline_data: Some(GeminiBlob { mime_type: mime_type.clone(), data: data.clone() }),
                ..Default::default()
            });
        }
        GeminiRequest {
            contents: vec![GeminiContent { role: Some("user".to_string()), parts }],
            system_instruction: None,
            generation_config: Some(GenerationConfig {
                response_modalities: Some(vec!["TEXT".to_string(), "IMAGE".to_string()]),
                ..Default::default()
            }),
            tools: Vec::new(),
        }
    }

    /// Builds a transcription request: the audio as inline data plus a short
    /// instruction, so a multimodal Gemini model returns the transcript as
    /// text.
    pub fn transcribe(mime_type: &str, audio_b64: &str, prompt: &str) -> Self {
        let parts = vec![
            GeminiPart { text: Some(prompt.to_string()), ..Default::default() },
            GeminiPart {
                inline_data: Some(GeminiBlob { mime_type: mime_type.to_string(), data: audio_b64.to_string() }),
                ..Default::default()
            },
        ];
        GeminiRequest {
            contents: vec![GeminiContent { role: Some("user".to_string()), parts }],
            system_instruction: None,
            generation_config: None,
            tools: Vec::new(),
        }
    }

    /// Builds a text-to-speech request: the text to speak, with
    /// `responseModalities: ["AUDIO"]` and the chosen prebuilt voice. The
    /// reply carries audio as an inline-data part.
    pub fn speech(text: &str, voice: &str) -> Self {
        GeminiRequest {
            contents: vec![GeminiContent {
                role: Some("user".to_string()),
                parts: vec![GeminiPart { text: Some(text.to_string()), ..Default::default() }],
            }],
            system_instruction: None,
            generation_config: Some(GenerationConfig {
                response_modalities: Some(vec!["AUDIO".to_string()]),
                speech_config: Some(json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}})),
                ..Default::default()
            }),
            tools: Vec::new(),
        }
    }
}

impl GeminiResponse {
    /// Extracts generated images as `(mime_type, base64)` pairs from the first
    /// candidate's inline-data parts.
    pub fn images(&self) -> Vec<(String, String)> {
        self.candidates
            .first()
            .and_then(|c| c.content.as_ref())
            .map(|content| {
                content
                    .parts
                    .iter()
                    .filter_map(|p| p.inline_data.as_ref().map(|b| (b.mime_type.clone(), b.data.clone())))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Concatenated answer text from the first candidate (skipping thinking
    /// parts) — used by the transcription path.
    pub fn text(&self) -> String {
        self.candidates
            .first()
            .and_then(|c| c.content.as_ref())
            .map(|content| {
                content
                    .parts
                    .iter()
                    .filter(|p| p.thought != Some(true))
                    .filter_map(|p| p.text.as_deref())
                    .collect::<String>()
            })
            .unwrap_or_default()
    }

    /// Token usage reported with the reply.
    pub fn usage(&self) -> Usage {
        self.usage_metadata
            .as_ref()
            .map(|u| Usage { input_tokens: u.prompt_token_count, output_tokens: u.candidates_token_count })
            .unwrap_or_default()
    }
}

impl From<&ChatRequest> for GeminiRequest {
    fn from(req: &ChatRequest) -> Self {
        let contents = req
            .messages
            .iter()
            .map(|msg| {
                let role = match msg.role {
                    Role::User => "user",
                    Role::Assistant => "model",
                };
                GeminiContent { role: Some(role.to_string()), parts: parts_from_message(msg) }
            })
            .collect();

        let system_instruction = req.system.as_ref().map(|s| GeminiContent {
            role: None,
            parts: vec![GeminiPart { text: Some(s.clone()), ..Default::default() }],
        });

        let has_schema = req.output_schema.is_some();
        let generation_config = GenerationConfig {
            max_output_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            seed: req.seed,
            stop_sequences: req.stop.clone(),
            response_mime_type: has_schema.then(|| "application/json".to_string()),
            response_json_schema: req.output_schema.clone(),
            response_modalities: None,
            thinking_config: thinking_config_from_effort(req.effort.as_deref()),
            speech_config: None,
        };

        let tools = if req.tools.is_empty() {
            Vec::new()
        } else {
            vec![GeminiTool {
                function_declarations: req
                    .tools
                    .iter()
                    .map(|t| GeminiFunctionDeclaration {
                        name: t.name.clone(),
                        description: t.description.clone(),
                        parameters: t.input_schema.clone(),
                    })
                    .collect(),
            }]
        };

        GeminiRequest { contents, system_instruction, generation_config: Some(generation_config), tools }
    }
}

// ── response ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiResponse {
    #[serde(default)]
    pub candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    pub usage_metadata: Option<GeminiUsage>,
    #[serde(default)]
    pub response_id: Option<String>,
    #[serde(default)]
    pub model_version: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiCandidate {
    #[serde(default)]
    pub content: Option<GeminiContent>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiUsage {
    #[serde(default)]
    pub prompt_token_count: u32,
    #[serde(default)]
    pub candidates_token_count: u32,
}

fn stop_reason_from_finish(reason: Option<&str>, has_tool_calls: bool) -> StopReason {
    if has_tool_calls {
        return StopReason::ToolUse;
    }
    match reason {
        Some("STOP") => StopReason::EndTurn,
        Some("MAX_TOKENS") => StopReason::MaxTokens,
        _ => StopReason::Other,
    }
}

impl From<GeminiResponse> for ChatResponse {
    fn from(resp: GeminiResponse) -> Self {
        let model = resp.model_version.clone().unwrap_or_default();
        let id = resp.response_id.clone().unwrap_or_else(|| "gemini".to_string());
        let usage = resp
            .usage_metadata
            .map(|u| Usage { input_tokens: u.prompt_token_count, output_tokens: u.candidates_token_count })
            .unwrap_or_default();

        let candidate = resp.candidates.into_iter().next().unwrap_or_default();
        let finish = candidate.finish_reason.clone();
        let parts = candidate.content.map(|c| c.parts).unwrap_or_default();

        let mut content = String::new();
        let mut tool_calls = Vec::new();
        for part in parts {
            if part.thought == Some(true) {
                continue;
            }
            if let Some(text) = part.text {
                content.push_str(&text);
            }
            if let Some(fc) = part.function_call {
                // Gemini calls have no id; use the function name as the id so a
                // later tool result can recover it (see module docs).
                tool_calls.push(ToolCall { id: fc.name.clone(), name: fc.name, input: fc.args });
            }
        }

        let stop_reason = stop_reason_from_finish(finish.as_deref(), !tool_calls.is_empty());
        ChatResponse { id, model, content, stop_reason, tool_calls, usage, tags: Vec::new() }
    }
}

// ── streaming (`:streamGenerateContent?alt=sse`) ────────────────────────────

/// Reassembles Gemini's SSE chunks (each a partial [`GeminiResponse`]) into
/// canonical [`StreamEvent`]s. Gemini sends a whole `functionCall` in one
/// chunk rather than argument deltas, so a call surfaces as a
/// `ToolCallStart` + a single `ToolCallDelta` carrying the full JSON args.
#[derive(Default)]
pub struct GeminiStreamDecoder {
    started_tools: std::collections::HashSet<String>,
}

impl GeminiStreamDecoder {
    pub fn decode(&mut self, chunk: GeminiResponse) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        let usage = chunk
            .usage_metadata
            .as_ref()
            .map(|u| Usage { input_tokens: u.prompt_token_count, output_tokens: u.candidates_token_count })
            .unwrap_or_default();

        let candidate = chunk.candidates.into_iter().next().unwrap_or_default();
        let finish = candidate.finish_reason.clone();
        let mut saw_tool = false;

        for part in candidate.content.map(|c| c.parts).unwrap_or_default() {
            if part.thought == Some(true) {
                continue;
            }
            if let Some(text) = part.text
                && !text.is_empty()
            {
                events.push(StreamEvent::TextDelta { text });
            }
            if let Some(fc) = part.function_call {
                saw_tool = true;
                if self.started_tools.insert(fc.name.clone()) {
                    events.push(StreamEvent::ToolCallStart { id: fc.name.clone(), name: fc.name.clone() });
                }
                events.push(StreamEvent::ToolCallDelta { id: fc.name.clone(), partial_input: fc.args.to_string() });
            }
        }

        if let Some(reason) = finish {
            events.push(StreamEvent::Done {
                stop_reason: stop_reason_from_finish(Some(&reason), saw_tool || !self.started_tools.is_empty()),
                usage,
            });
        }
        events
    }
}

/// Renders a canonical stream as Gemini `:streamGenerateContent` SSE
/// (`data: {GenerateContentResponse}`), for a client hitting a native-Gemini
/// surface. Not used by the OpenAI/Anthropic client endpoints, which have
/// their own renderers — kept for symmetry and native passthrough tests.
#[allow(dead_code)]
pub fn render_stream<S>(mut events: S, model: String) -> ReceiverStream<anyhow::Result<Bytes>>
where
    S: Stream<Item = anyhow::Result<StreamEvent>> + Unpin + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(async move {
        while let Some(item) = events.next().await {
            let event = match item {
                Ok(e) => e,
                Err(err) => {
                    tx.send(Err(err)).await.ok();
                    return;
                }
            };
            let chunk = match event {
                StreamEvent::TextDelta { text } => json!({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}],
                    "modelVersion": &model,
                }),
                StreamEvent::ToolCallStart { .. } => continue,
                StreamEvent::ToolCallDelta { id, partial_input } => json!({
                    "candidates": [{"content": {"role": "model", "parts": [{
                        "functionCall": {"name": id, "args": serde_json::from_str::<serde_json::Value>(&partial_input).unwrap_or(serde_json::Value::Null)}
                    }]}}],
                    "modelVersion": &model,
                }),
                StreamEvent::Done { stop_reason, usage } => {
                    let reason = match stop_reason {
                        StopReason::MaxTokens => "MAX_TOKENS",
                        StopReason::ToolUse | StopReason::EndTurn | StopReason::Other => "STOP",
                    };
                    json!({
                        "candidates": [{"content": {"role": "model", "parts": []}, "finishReason": reason}],
                        "usageMetadata": {"promptTokenCount": usage.input_tokens, "candidatesTokenCount": usage.output_tokens},
                        "modelVersion": &model,
                    })
                }
            };
            if tx.send(Ok(Bytes::from(format!("data: {chunk}\n\n")))).await.is_err() {
                return;
            }
        }
    });
    ReceiverStream::new(rx)
}

// ── embeddings (`:batchEmbedContents`) ──────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct GeminiEmbedRequest {
    pub requests: Vec<GeminiEmbedOne>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiEmbedOne {
    /// Must be the fully-qualified `models/{id}` form.
    pub model: String,
    pub content: GeminiContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_dimensionality: Option<u32>,
}

impl GeminiEmbedRequest {
    /// One embed request per input string, each tagged with the
    /// fully-qualified model name Gemini's batch endpoint requires.
    pub fn new(model: &str, inputs: &[String], dimensions: Option<u32>) -> Self {
        let qualified = format!("models/{model}");
        GeminiEmbedRequest {
            requests: inputs
                .iter()
                .map(|text| GeminiEmbedOne {
                    model: qualified.clone(),
                    content: GeminiContent {
                        role: None,
                        parts: vec![GeminiPart { text: Some(text.clone()), ..Default::default() }],
                    },
                    output_dimensionality: dimensions,
                })
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GeminiEmbedResponse {
    #[serde(default)]
    pub embeddings: Vec<GeminiEmbedding>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct GeminiEmbedding {
    #[serde(default)]
    pub values: Vec<f32>,
}

// ── discovery (`GET {base_url}/models`) ─────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct GeminiModelsResponse {
    #[serde(default)]
    pub models: Vec<GeminiModelEntry>,
    #[serde(default)]
    pub next_page_token: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiModelEntry {
    /// e.g. `"models/gemini-2.5-flash"`.
    pub name: String,
    #[serde(default)]
    pub input_token_limit: Option<u64>,
}

impl GeminiModelEntry {
    /// The bare model id (`"gemini-2.5-flash"`), stripped of the `models/`
    /// prefix Gemini reports.
    pub fn id(&self) -> String {
        self.name.strip_prefix("models/").unwrap_or(&self.name).to_string()
    }

    /// Whether this model returns images (identified by name, since Gemini
    /// reports no output-modality field and image models use `generateContent`
    /// like every other model).
    pub fn is_image_model(&self) -> bool {
        let id = self.id();
        id.contains("image") || id.contains("nano-banana")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::Tool;

    fn req(messages: Vec<Message>) -> ChatRequest {
        ChatRequest {
            model: "gemini-2.5-flash".to_string(),
            system: None,
            messages,
            max_tokens: Some(256),
            temperature: Some(0.5),
            top_p: None,
            seed: None,
            stop: Vec::new(),
            thinking: None,
            effort: None,
            task_budget: None,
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
    fn maps_roles_system_and_generation_config() {
        let mut r = req(vec![Message::text(Role::User, "hi"), Message::text(Role::Assistant, "hello")]);
        r.system = Some("be terse".to_string());
        let g = GeminiRequest::from(&r);
        assert_eq!(g.contents[0].role.as_deref(), Some("user"));
        assert_eq!(g.contents[1].role.as_deref(), Some("model"));
        assert_eq!(g.system_instruction.unwrap().parts[0].text.as_deref(), Some("be terse"));
        let gc = g.generation_config.unwrap();
        assert_eq!(gc.max_output_tokens, Some(256));
        assert_eq!(gc.temperature, Some(0.5));
        // unset sampling params stay out of the body
        let body = serde_json::to_value(GenerationConfig { ..Default::default() }).unwrap();
        assert_eq!(body, json!({}));
    }

    #[test]
    fn passes_top_p_seed_and_stop_through() {
        let mut r = req(vec![Message::text(Role::User, "hi")]);
        r.top_p = Some(0.9);
        r.seed = Some(7);
        r.stop = vec!["END".to_string()];
        let body = serde_json::to_value(GeminiRequest::from(&r).generation_config.unwrap()).unwrap();
        assert_eq!(body["topP"], json!(0.9));
        assert_eq!(body["seed"], json!(7));
        assert_eq!(body["stopSequences"], json!(["END"]));
    }

    #[test]
    fn image_part_becomes_inline_data() {
        let r = req(vec![Message {
            role: Role::User,
            content: vec![ContentPart::Image { media_type: "image/png".to_string(), data: "abc".to_string() }],
        }]);
        let g = GeminiRequest::from(&r);
        let blob = g.contents[0].parts[0].inline_data.as_ref().unwrap();
        assert_eq!(blob.mime_type, "image/png");
        assert_eq!(blob.data, "abc");
    }

    #[test]
    fn tool_use_and_result_round_trip_by_name() {
        let r = req(vec![
            Message {
                role: Role::Assistant,
                content: vec![ContentPart::ToolUse {
                    id: "get_weather".to_string(),
                    name: "get_weather".to_string(),
                    input: json!({"city": "nyc"}),
                }],
            },
            Message {
                role: Role::User,
                content: vec![ContentPart::ToolResult {
                    tool_use_id: "get_weather".to_string(),
                    content: "sunny".to_string(),
                }],
            },
        ]);
        let g = GeminiRequest::from(&r);
        assert_eq!(g.contents[0].parts[0].function_call.as_ref().unwrap().name, "get_weather");
        let fr = g.contents[1].parts[0].function_response.as_ref().unwrap();
        assert_eq!(fr.name, "get_weather");
        assert_eq!(fr.response, json!({"output": "sunny"}));
    }

    #[test]
    fn tools_map_to_function_declarations() {
        let mut r = req(vec![Message::text(Role::User, "hi")]);
        r.tools = vec![Tool {
            name: "get_weather".to_string(),
            description: Some("looks up weather".to_string()),
            input_schema: json!({"type": "object"}),
        }];
        let g = GeminiRequest::from(&r);
        assert_eq!(g.tools[0].function_declarations[0].name, "get_weather");
    }

    #[test]
    fn output_schema_sets_json_mime_and_schema() {
        let mut r = req(vec![Message::text(Role::User, "hi")]);
        r.output_schema = Some(json!({"type": "object"}));
        let g = GeminiRequest::from(&r);
        let gc = g.generation_config.unwrap();
        assert_eq!(gc.response_mime_type.as_deref(), Some("application/json"));
        assert_eq!(gc.response_json_schema, Some(json!({"type": "object"})));
    }

    #[test]
    fn response_text_and_usage_parse() {
        let resp: GeminiResponse = serde_json::from_value(json!({
            "candidates": [{"content": {"parts": [{"text": "hello there"}], "role": "model"}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3},
            "modelVersion": "gemini-2.5-flash",
            "responseId": "abc",
        }))
        .unwrap();
        let chat: ChatResponse = resp.into();
        assert_eq!(chat.content, "hello there");
        assert_eq!(chat.stop_reason, StopReason::EndTurn);
        assert_eq!(chat.usage.input_tokens, 8);
        assert_eq!(chat.usage.output_tokens, 3);
        assert_eq!(chat.model, "gemini-2.5-flash");
    }

    #[test]
    fn response_function_call_becomes_tool_use() {
        let resp: GeminiResponse = serde_json::from_value(json!({
            "candidates": [{"content": {"parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "nyc"}}}
            ], "role": "model"}, "finishReason": "STOP"}],
        }))
        .unwrap();
        let chat: ChatResponse = resp.into();
        assert_eq!(chat.stop_reason, StopReason::ToolUse);
        assert_eq!(chat.tool_calls.len(), 1);
        assert_eq!(chat.tool_calls[0].name, "get_weather");
        assert_eq!(chat.tool_calls[0].id, "get_weather");
    }

    #[test]
    fn thought_parts_are_skipped() {
        let resp: GeminiResponse = serde_json::from_value(json!({
            "candidates": [{"content": {"parts": [
                {"text": "secret", "thought": true},
                {"text": "answer"}
            ], "role": "model"}, "finishReason": "STOP"}],
        }))
        .unwrap();
        let chat: ChatResponse = resp.into();
        assert_eq!(chat.content, "answer");
    }

    #[test]
    fn stream_decoder_emits_text_then_done() {
        let mut d = GeminiStreamDecoder::default();
        let e = d
            .decode(serde_json::from_value(json!({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})).unwrap());
        assert_eq!(e, vec![StreamEvent::TextDelta { text: "hi".to_string() }]);
        let e = d.decode(
            serde_json::from_value(json!({
                "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1},
            }))
            .unwrap(),
        );
        assert_eq!(
            e,
            vec![StreamEvent::Done {
                stop_reason: StopReason::EndTurn,
                usage: Usage { input_tokens: 2, output_tokens: 1 },
            }]
        );
    }

    #[test]
    fn model_entry_id_strips_prefix_and_flags() {
        let e = GeminiModelEntry { name: "models/gemini-3-pro-image".to_string(), input_token_limit: Some(1_000_000) };
        assert_eq!(e.id(), "gemini-3-pro-image");
        assert!(e.is_image_model());
    }
}
