//! Compliance gate: decides which callers may use the router, and records
//! every decision to a JSONL file for reporting.
//!
//! Configured by a `[compliance]` table. Without one, the gate is off: nothing
//! is checked and nothing is written.
//!
//! ```toml
//! [compliance]
//! mode            = "report"              # or "enforce"
//! allowed_clients = ["alice-laptop"]      # names from [server.api_keys], or kith subject DIDs
//! log             = "compliance.jsonl"    # relative paths are relative to the config file
//! ```
//!
//! - `report` never refuses. Each request is logged as `allowed`, or as
//!   `would_block` when `enforce` would have refused it.
//! - `enforce` refuses, with `403`, every caller that is not in
//!   `allowed_clients`. The router refuses to start in this mode without
//!   authentication, and when an allowed name cannot be produced by
//!   authentication, which would lock that person out.
//!
//! The gate runs in the authorization middleware, not as a plugin. Plugins are
//! skipped for streamed requests, and coding agents always stream, so a plugin
//! would miss most of the traffic it exists to see.
//!
//! The log holds who called, when, which path, and the decision. Token counts and
//! models stay in the request log, which already records `client` per request.
//! Requests that fail authentication are not logged here.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

use anyhow::Context;
use serde::{Deserialize, Serialize};

/// Schema tag written on every compliance line.
pub const SCHEMA: &str = "llmrouter.compliance/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Report,
    Enforce,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Report => "report",
            Mode::Enforce => "enforce",
        }
    }
}

/// The `[compliance]` table as written in `config.toml`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ComplianceConfig {
    pub mode: Mode,
    pub allowed_clients: Vec<String>,
    /// JSONL file to append to. Empty string means no file; refusals still go to
    /// the tracing log. A relative path is relative to the config file.
    pub log: String,
}

impl Default for ComplianceConfig {
    fn default() -> Self {
        Self { mode: Mode::Report, allowed_clients: Vec::new(), log: "compliance.jsonl".to_string() }
    }
}

/// The gate itself, shared through `AppState`.
pub struct Compliance {
    enabled: bool,
    mode: Mode,
    allowed: Vec<String>,
    /// Opened once at startup, so a bad path fails the start rather than losing lines later.
    log: Option<Mutex<std::fs::File>>,
}

impl Default for Compliance {
    fn default() -> Self {
        Self::disabled()
    }
}

/// One line of the compliance log.
#[derive(Debug, Serialize)]
pub struct Access<'a> {
    pub schema: &'static str,
    pub ts_ms: u64,
    /// The name the caller authenticated as, or `null` when unauthenticated.
    pub client: Option<&'a str>,
    pub path: &'a str,
    pub mode: &'static str,
    /// `allowed`, `would_block` (report mode) or `blocked` (enforce mode).
    pub decision: &'static str,
    /// Why a caller was not allowed: `unauthenticated` or `not_allowed`.
    pub reason: Option<&'static str>,
}

/// Refused callers get this message. It does not say who is allowed.
pub const DENIED_MESSAGE: &str = "this gateway is not available to this credential under company policy";

impl Compliance {
    /// No `[compliance]` section: nothing is checked and nothing is written.
    pub fn disabled() -> Self {
        Self { enabled: false, mode: Mode::Report, allowed: Vec::new(), log: None }
    }

    /// Validates `config` and opens its log. `base_dir` is the directory of the
    /// config file, which a relative `log` is resolved against. `can_produce`
    /// says whether authentication can produce a caller name; `None` means it
    /// can't tell (see [`crate::auth::Auth::can_produce`]).
    pub fn from_config(
        config: &ComplianceConfig,
        base_dir: &Path,
        can_produce: impl Fn(&str) -> Option<bool>,
    ) -> anyhow::Result<Self> {
        if config.mode == Mode::Enforce && config.allowed_clients.is_empty() {
            anyhow::bail!("[compliance] mode = \"enforce\" needs at least one name in allowed_clients");
        }
        for name in &config.allowed_clients {
            match can_produce(name) {
                Some(true) => {}
                Some(false) => {
                    let message = format!(
                        "[compliance] allowed_clients names \"{name}\", which is neither a [server.api_keys] name nor a [server.kith] subject; check the spelling"
                    );
                    if config.mode == Mode::Enforce {
                        anyhow::bail!("{message}");
                    }
                    tracing::warn!("{message}");
                }
                None => tracing::info!(
                    "[compliance] allowed_clients names \"{name}\", which [server.kith] accepts any subject for, so it can't be checked"
                ),
            }
        }
        let log = if config.log.is_empty() {
            None
        } else {
            Some(Mutex::new(open_log(&base_dir.join(&config.log))?))
        };
        Ok(Self { enabled: true, mode: config.mode, allowed: config.allowed_clients.clone(), log })
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The decision for one request, and the reason when it is not `allowed`.
    /// Returns `(decision, reason)` with `decision` as the log's string.
    pub fn decide(&self, caller: Option<&str>) -> (&'static str, Option<&'static str>) {
        let reason = match caller {
            None => "unauthenticated",
            Some(name) if self.allowed.iter().any(|allowed| allowed == name) => return ("allowed", None),
            Some(_) => "not_allowed",
        };
        match self.mode {
            Mode::Report => ("would_block", Some(reason)),
            Mode::Enforce => ("blocked", Some(reason)),
        }
    }

    /// Decides and records one request. `Err` means the request must be refused.
    /// With the gate off, every request is let through and nothing is written.
    pub async fn admit(&self, caller: Option<&str>, path: &str) -> Result<(), &'static str> {
        if !self.enabled {
            return Ok(());
        }
        let (decision, reason) = self.decide(caller);
        let entry = Access {
            schema: SCHEMA,
            ts_ms: now_ms(),
            client: caller,
            path,
            mode: self.mode.as_str(),
            decision,
            reason,
        };
        self.record(&entry);
        if decision == "blocked" { Err(DENIED_MESSAGE) } else { Ok(()) }
    }

    /// Writes one line. The write is small and blocking, so it is quick in
    /// practice. A failed write is logged and does not change the request.
    fn record(&self, entry: &Access<'_>) {
        if entry.decision != "allowed" {
            tracing::info!(client = ?entry.client, path = entry.path, decision = entry.decision, "compliance");
        }
        let Some(log) = &self.log else { return };
        let mut line = match serde_json::to_string(entry) {
            Ok(line) => line,
            Err(err) => {
                tracing::warn!("failed to serialize compliance entry: {err}");
                return;
            }
        };
        line.push('\n');
        let mut file = log.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(err) = file.write_all(line.as_bytes()) {
            tracing::warn!("failed to write compliance log: {err}");
        }
    }
}

/// Opens (or creates) the log for appending. A new file is readable by its
/// owner only: it names every caller and path.
fn open_log(path: &Path) -> anyhow::Result<std::fs::File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path).with_context(|| format!("opening compliance log {}", path.display()))
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn config(mode: Mode, allowed: &[&str], log: &str) -> ComplianceConfig {
        ComplianceConfig {
            mode,
            allowed_clients: allowed.iter().map(|s| s.to_string()).collect(),
            log: log.to_string(),
        }
    }

    /// A gate with no log, where every name can be produced.
    fn gate(mode: Mode, allowed: &[&str]) -> Compliance {
        Compliance::from_config(&config(mode, allowed, ""), Path::new("."), |_| Some(true)).unwrap()
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("compliance-{name}-{}", now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn report_mode_allows_everyone_and_names_what_enforce_would_block() {
        let gate = gate(Mode::Report, &["laptop"]);
        assert_eq!(gate.decide(Some("laptop")), ("allowed", None));
        assert_eq!(gate.decide(Some("personal")), ("would_block", Some("not_allowed")));
        assert_eq!(gate.decide(None), ("would_block", Some("unauthenticated")));
    }

    #[test]
    fn enforce_mode_blocks_unlisted_and_unauthenticated_callers() {
        let gate = gate(Mode::Enforce, &["laptop"]);
        assert_eq!(gate.decide(Some("laptop")), ("allowed", None));
        assert_eq!(gate.decide(Some("personal")), ("blocked", Some("not_allowed")));
        assert_eq!(gate.decide(None), ("blocked", Some("unauthenticated")));
    }

    #[test]
    fn enforce_without_any_allowed_client_is_refused_at_config_time() {
        assert!(Compliance::from_config(&config(Mode::Enforce, &[], ""), Path::new("."), |_| Some(true)).is_err());
        assert!(Compliance::from_config(&config(Mode::Report, &[], ""), Path::new("."), |_| Some(true)).is_ok());
    }

    #[test]
    fn names_match_exactly() {
        let gate = gate(Mode::Enforce, &["laptop"]);
        assert_eq!(gate.decide(Some("Laptop")), ("blocked", Some("not_allowed")));
        assert_eq!(gate.decide(Some("laptop ")), ("blocked", Some("not_allowed")));
    }

    #[tokio::test]
    async fn admit_refuses_only_in_enforce_mode() {
        let report = gate(Mode::Report, &["laptop"]);
        assert!(report.admit(Some("personal"), "/v1/messages").await.is_ok());

        let enforce = gate(Mode::Enforce, &["laptop"]);
        assert_eq!(enforce.admit(Some("personal"), "/v1/messages").await, Err(DENIED_MESSAGE));
        assert!(enforce.admit(Some("laptop"), "/v1/messages").await.is_ok());
    }

    #[tokio::test]
    async fn the_disabled_gate_lets_everything_through_and_writes_nothing() {
        let gate = Compliance::disabled();
        assert!(gate.admit(None, "/v1/messages").await.is_ok());
        assert!(gate.admit(Some("anyone"), "/v1/messages").await.is_ok());
    }

    #[test]
    fn enforce_refuses_an_allowed_name_that_authentication_cannot_produce() {
        let names = |name: &str| Some(name == "laptop");
        let typo = config(Mode::Enforce, &["laptop", "lapotp"], "");
        let err = Compliance::from_config(&typo, Path::new("."), names).err().expect("typo should be refused");
        assert!(err.to_string().contains("lapotp"), "{err}");

        // Report mode only warns: the gate still records what enforce would do.
        let report = config(Mode::Report, &["laptop", "lapotp"], "");
        assert!(Compliance::from_config(&report, Path::new("."), names).is_ok());
    }

    #[test]
    fn a_kith_wildcard_cannot_be_checked_so_its_names_are_not_refused() {
        let unknown = config(Mode::Enforce, &["did:kith:ada"], "");
        assert!(Compliance::from_config(&unknown, Path::new("."), |_| None).is_ok());
    }

    #[tokio::test]
    async fn a_relative_log_is_opened_in_the_config_directory_at_startup() {
        let dir = scratch_dir("relative");
        let gate = Compliance::from_config(&config(Mode::Report, &["laptop"], "compliance.jsonl"), &dir, |_| Some(true))
            .unwrap();
        assert!(dir.join("compliance.jsonl").exists(), "the log should exist before any request");
        gate.admit(Some("laptop"), "/v1/messages").await.unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("compliance.jsonl")).unwrap().lines().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_log_that_cannot_be_opened_fails_startup() {
        let dir = scratch_dir("missing").join("no-such-dir");
        let result = Compliance::from_config(&config(Mode::Report, &[], "compliance.jsonl"), &dir, |_| Some(true));
        assert!(result.is_err(), "a log in a missing directory must stop the start");
    }

    #[cfg(unix)]
    #[test]
    fn a_new_log_is_readable_by_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch_dir("private");
        let _gate = Compliance::from_config(&config(Mode::Report, &[], "compliance.jsonl"), &dir, |_| Some(true))
            .unwrap();
        let mode = std::fs::metadata(dir.join("compliance.jsonl")).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_log_line_has_the_documented_fields() {
        let entry = Access {
            schema: SCHEMA,
            ts_ms: 1,
            client: Some("laptop"),
            path: "/v1/messages",
            mode: "report",
            decision: "allowed",
            reason: None,
        };
        let value: serde_json::Value = serde_json::from_str(&serde_json::to_string(&entry).unwrap()).unwrap();
        assert_eq!(value["schema"], "llmrouter.compliance/v1");
        assert_eq!(value["client"], "laptop");
        assert_eq!(value["decision"], "allowed");
        assert!(value["reason"].is_null());
    }

    #[tokio::test]
    async fn admit_appends_one_line_per_request_to_the_log() {
        let dir = scratch_dir("append");
        let path = dir.join("compliance.jsonl");
        let gate = Compliance::from_config(
            &config(Mode::Enforce, &["laptop"], path.to_str().unwrap()),
            Path::new("."),
            |_| Some(true),
        )
        .unwrap();
        let _ = gate.admit(Some("laptop"), "/v1/messages").await;
        let _ = gate.admit(Some("personal"), "/v1/messages").await;
        let _ = gate.admit(None, "/v1/chat/completions").await;

        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let decisions: Vec<String> = text
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap()["decision"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(decisions, ["allowed", "blocked", "blocked"]);
    }

    #[test]
    fn a_config_without_compliance_has_no_gate() {
        let config: crate::config::Config = toml::from_str(
            r#"
            [[providers]]
            name = "ollama"
            format = "openai"
            base_url = "http://127.0.0.1:11434/v1"
            "#,
        )
        .unwrap();
        assert!(config.compliance.is_none());
    }
}
