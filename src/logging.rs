//! Appends one line of JSON per request/response pair to a log file, for
//! debugging and auditing what the router sent upstream and got back.
//!
//! The SSE feed (`/dashboard/events`) broadcasts [`RouterEvent`] values —
//! both mid-flight `Start` events (emitted as soon as a request enters the
//! pipeline) and final `Complete` events (emitted when a response is ready).

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::canonical::{ChatResponse, Message, RouteChoice};

/// Wire format for the SSE feed. Both the TUI and the browser dashboard
/// parse this; the `type` field discriminates the variant.
///
/// Note: `u128` is not supported by `serde_json`, so all timestamps and
/// durations use `u64` (ms-since-epoch fits comfortably in u64 until the
/// year 292 million).
#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
// `Complete` dwarfs the others, but every event is serialized as soon as
// it's built, so boxing it would buy nothing.
#[allow(clippy::large_enum_variant)]
pub enum RouterEvent {
    /// Emitted immediately when a request enters `dispatch`, before
    /// classifiers or routing run. Lets the UI show in-flight requests.
    Start {
        id: u64,
        ts_ms: u64,
        /// Model name as the client sent it.
        model: String,
        /// Number of requests currently in flight (including this one).
        in_flight: u64,
    },
    /// Emitted after classifiers run, before routing. `tags` may be empty.
    Classified { id: u64, ts_ms: u64, tags: Vec<String> },
    /// Emitted after the router resolves a provider and model, before the
    /// upstream call goes out.
    Routed { id: u64, ts_ms: u64, provider: String, model: String },
    /// Emitted when the pipeline finishes (response or error). `id` matches
    /// the corresponding `Start` event.
    Complete {
        id: u64,
        #[serde(flatten)]
        entry: LogEntry,
    },
}

#[derive(Serialize, Deserialize)]
pub struct LogEntry {
    pub ts_ms: u64,
    /// Who made the request: the name of the API key it presented (e.g.
    /// `"laptop"`, or `"default"` for `[server] api_key_env`'s), or the
    /// subject DID of its kith access token. Absent on an unauthenticated
    /// server. See [`crate::auth`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
    pub provider: String,
    /// Model name as requested by the client.
    pub requested_model: String,
    /// Model name actually sent to the provider (after `rewrite_model`).
    pub sent_model: String,
    pub duration_ms: u64,
    /// Tags assigned by `classifiers` before routing (see
    /// [`crate::classifiers`]), e.g. `["vision"]`.
    pub tags: Vec<String>,
    /// OTel trace id for this request (hex string), if telemetry is enabled.
    /// Lets a JSONL log line be pasted straight into a tracing backend's
    /// search to find the matching trace.
    #[serde(default)]
    pub trace_id: Option<String>,
    /// The models the `cev` and `llm` classifiers picked for this request,
    /// if enabled (see [`crate::classifiers`]) — whether or not a router
    /// rule then acted on them.
    #[serde(default)]
    pub routes: Vec<RouteChoice>,
    /// Ids of plugins that actively mutated req/resp (see [`crate::plugins`]).
    pub plugins: Vec<String>,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub response: Option<ChatResponse>,
    pub error: Option<String>,
    /// Token usage for streamed requests, where there is no complete
    /// `response` to carry it — captured from the stream's final
    /// `Done` event. `None` for non-streamed requests (their usage lives in
    /// `response.usage`) and for streams that ended without reporting usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<crate::canonical::Usage>,
    /// Streamed requests: milliseconds from sending the request upstream to
    /// the first token (see [`crate::speed`]). `None` for non-streamed
    /// requests and streams that sent no token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    /// Streamed requests: output tokens per second after the first token,
    /// when the upstream reported its token count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
}

impl LogEntry {
    pub fn now_ms() -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
    }
}

pub struct RequestLogger {
    file: Mutex<std::fs::File>,
    /// See `LoggingConfig::bodies`.
    bodies: bool,
}

impl RequestLogger {
    pub fn new(path: &str) -> anyhow::Result<Self> {
        let path = Path::new(path);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        // The log holds every prompt and response, so a new one is readable
        // by its owner only.
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(path)?;
        Ok(RequestLogger { file: Mutex::new(file), bodies: true })
    }

    /// Whether lines keep prompts and replies (see `LoggingConfig::bodies`).
    pub fn with_bodies(mut self, bodies: bool) -> Self {
        self.bodies = bodies;
        self
    }

    /// Writes one serialized [`RouterEvent`], without its prompt and reply
    /// unless this logger keeps bodies.
    pub fn log_event(&self, line: &str) {
        if self.bodies {
            return self.log_line(line);
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(mut value) => {
                strip_bodies(&mut value);
                self.log_line(&value.to_string());
            }
            Err(err) => tracing::warn!("failed to re-read log entry: {err}"),
        }
    }

    /// Appends a pre-serialized JSON line to the log file.
    pub fn log_line(&self, line: &str) {
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(err) = writeln!(file, "{line}") {
            tracing::warn!("failed to write log entry: {err}");
        }
    }
}

/// Empties a `Complete` line's prompt and reply text — `system`, `messages`,
/// and the response's `content` and `tool_calls` — leaving the fields in
/// place so the line still reads back as a [`RouterEvent`]. Usage, stop
/// reason and the rest stay.
fn strip_bodies(value: &mut serde_json::Value) {
    use serde_json::Value;

    let Some(entry) = value.as_object_mut() else { return };
    entry.insert("system".into(), Value::Null);
    entry.insert("messages".into(), Value::Array(Vec::new()));
    if let Some(response) = entry.get_mut("response").and_then(|r| r.as_object_mut()) {
        response.insert("content".into(), Value::String(String::new()));
        response.remove("tool_calls");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn router_event_complete_roundtrip() {
        let json = r#"{"type":"complete","id":0,"ts_ms":1781573245225,"provider":"ollama","requested_model":"llama3.1:8b","sent_model":"llama3.1:8b","duration_ms":5978,"tags":[],"plugins":[],"system":null,"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"response":null,"error":null}"#;
        let event: RouterEvent = serde_json::from_str(json).expect("deser failed");
        match event {
            RouterEvent::Complete { id, entry } => {
                assert_eq!(id, 0);
                assert_eq!(entry.provider, "ollama");
            }
            _ => panic!("wrong variant"),
        }
    }
    #[cfg(unix)]
    #[test]
    fn a_new_log_is_readable_by_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("oslr-log-mode-{}", std::process::id()));
        let path = dir.join("requests.jsonl");
        let logger = RequestLogger::new(path.to_str().unwrap()).unwrap();
        logger.log_line("{}");

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn router_event_start_roundtrip() {
        let json = r#"{"type":"start","id":1,"ts_ms":1781573328452,"model":"llama3.1:8b","in_flight":2}"#;
        let event: RouterEvent = serde_json::from_str(json).unwrap();
        assert!(matches!(event, RouterEvent::Start { id: 1, .. }));
    }

    #[test]
    fn without_bodies_a_line_keeps_everything_but_the_text() {
        let line = r#"{"type":"complete","id":3,"ts_ms":1,"provider":"p","requested_model":"m","sent_model":"m","duration_ms":5,"tags":[],"trace_id":"abc","plugins":[],"system":"secret system","messages":[{"role":"user","content":[{"type":"text","text":"secret prompt"}]}],"response":{"id":"r","model":"m","content":"secret reply","stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}},"error":null}"#;
        let mut value: serde_json::Value = serde_json::from_str(line).unwrap();
        strip_bodies(&mut value);
        let out = value.to_string();
        assert!(!out.contains("secret"), "{out}");
        assert!(out.contains(r#""trace_id":"abc""#) && out.contains(r#""input_tokens":7"#), "{out}");
        let event: RouterEvent = serde_json::from_str(&out).unwrap();
        assert!(matches!(event, RouterEvent::Complete { .. }));
    }
}
