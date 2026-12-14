//! Who may call the router: API keys, each with a name for the request log,
//! and access tokens signed by a [kith](https://github.com/CarterCole/kith)
//! hub. See `docs/security.md`.
//!
//! A kith access token lives 15 minutes, so a client that can't keep a
//! secret — a micro VM whose memory may leak, say — can hold one in place of
//! a key: whoever copies it out has minutes, not forever. The long-lived key
//! that mints tokens stays with whoever runs `kith token`.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Deserialize;
use serde_json::Value;

use crate::config::{ApiKeyEntry, KeyLimits, KithAuthConfig, ServerConfig};

/// What the key `[server] api_key_env` names is called in the request log.
pub const DEFAULT_KEY_NAME: &str = "default";

/// The credentials the router accepts. With none configured, the server is
/// unauthenticated (and only answers to this machine's names — see
/// `server::host_allowed`).
pub struct Auth {
    keys: Vec<NamedKey>,
    kith: Option<KithVerifier>,
}

struct NamedKey {
    name: String,
    secret: String,
    limits: Arc<KeyLimits>,
}

impl Auth {
    /// Reads every key `server` names from the environment (via `env`), and
    /// sets up `[server.kith]` if it's there. Fails on a variable that isn't
    /// set or is empty, rather than run with less protection than the config
    /// asks for.
    pub fn from_config(server: &ServerConfig, env: impl Fn(&str) -> Option<String>) -> anyhow::Result<Self> {
        let mut keys: Vec<NamedKey> = Vec::new();
        let named = server
            .api_key_env
            .iter()
            .map(|var| {
                let limits = KeyLimits { env: var.clone(), ..KeyLimits::default() };
                (DEFAULT_KEY_NAME, limits, format!("[server] api_key_env = \"{var}\""))
            })
            .chain(server.api_keys.iter().map(|(name, entry)| {
                let setting = match entry {
                    ApiKeyEntry::Env(var) => format!("[server.api_keys] {name} = \"{var}\""),
                    ApiKeyEntry::Limited(limits) => {
                        format!("[server.api_keys] {name} = {{ env = \"{}\", … }}", limits.env)
                    }
                };
                (name.as_str(), entry.limits(), setting)
            }));
        for (name, limits, setting) in named {
            let var = &limits.env;
            if name.is_empty() {
                bail!("[server.api_keys] has a key with an empty name");
            }
            let secret = env(var).with_context(|| format!("{setting} but that variable is not set"))?;
            if secret.is_empty() {
                bail!("{setting} but that variable is empty");
            }
            if keys.iter().any(|k| k.name == name) {
                bail!("{setting}: there's already a key named \"{name}\"");
            }
            if let Some(other) = keys.iter().find(|k| k.secret == secret) {
                bail!("{setting} holds the same key as \"{}\"; give each client its own", other.name);
            }
            check_limits(name, &limits)?;
            keys.push(NamedKey { name: name.to_string(), secret, limits: Arc::new(limits) });
        }

        let kith = server.kith.as_ref().map(KithVerifier::new).transpose()?;
        Ok(Auth { keys, kith })
    }

    /// No credentials at all: every request is let through.
    #[cfg(test)]
    pub fn none() -> Self {
        Auth { keys: Vec::new(), kith: None }
    }

    /// Whether any credential is required.
    pub fn is_enabled(&self) -> bool {
        !self.keys.is_empty() || self.kith.is_some()
    }

    /// Whether authentication can ever produce the caller name `name`: a key's
    /// name, or a kith subject. `None` when a kith hub accepts any subject, so
    /// the name can't be checked here.
    pub fn can_produce(&self, name: &str) -> Option<bool> {
        if self.keys.iter().any(|key| key.name == name) {
            return Some(true);
        }
        match &self.kith {
            None => Some(false),
            Some(kith) => kith.subjects.as_ref().map(|subjects| subjects.contains(name)),
        }
    }

    /// One line per kind of credential accepted, for the startup log.
    pub fn describe(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if !self.keys.is_empty() {
            let names: Vec<String> = self
                .keys
                .iter()
                .map(|k| if k.limits.is_limited() { format!("{} (limited)", k.name) } else { k.name.clone() })
                .collect();
            lines.push(format!("accepting API keys: {}", names.join(", ")));
        }
        if let Some(kith) = &self.kith {
            lines.push(format!("accepting kith access tokens from {} for {}", kith.issuer, kith.audience));
            if let Some(sessions) = &kith.sessions {
                lines.push(format!("accepting device-signed kith session tokens, logs from {}", sessions.kel_url));
            }
        }
        lines
    }

    /// Fetches the kith hub's signing keys now, so a hub that can't be
    /// reached shows up in the startup log rather than as the first 401.
    pub async fn prefetch(&self) {
        if let Some(kith) = &self.kith {
            kith.keys(false).await;
        }
    }

    /// Who `credential` (as `server::presented_key` found it) says the
    /// caller is: a key's name, or a kith token's subject DID. `None` if it
    /// proves nothing.
    pub async fn authenticate(&self, credential: &str) -> Option<String> {
        if let Some(name) = self.key_name(credential) {
            return Some(name.to_string());
        }
        // A compact JWS has dots; an API key that's wrong needn't go further.
        let kith = self.kith.as_ref().filter(|_| credential.contains('.'))?;
        match kith.verify(credential).await {
            Ok(subject) => Some(subject),
            Err(err) => {
                tracing::info!("refused a kith access token: {err}");
                None
            }
        }
    }

    /// The limits on the key named `name`. `None` for a kith subject or an
    /// unknown name: those aren't limited.
    pub fn limits(&self, name: &str) -> Option<Arc<KeyLimits>> {
        self.keys
            .iter()
            .find(|k| k.name == name)
            .map(|k| k.limits.clone())
            .filter(|l| l.is_limited() || l.requests_per_min.is_some())
    }

    /// Every limited key's providers, for checking them against the
    /// configured providers at startup.
    pub fn limited_providers(&self) -> impl Iterator<Item = (&str, &str)> {
        self.keys.iter().flat_map(|k| k.limits.providers.iter().map(move |p| (k.name.as_str(), p.as_str())))
    }

    /// Name of the key `presented` is. Compares it with every key, so how
    /// long that takes doesn't say which (if any) it came close to.
    fn key_name(&self, presented: &str) -> Option<&str> {
        let mut found = None;
        for key in &self.keys {
            if keys_match(presented, &key.secret) && found.is_none() {
                found = Some(key.name.as_str());
            }
        }
        found
    }
}

/// Rejects limits that can't be met, so a typo shows up at startup rather
/// than as a key that can do nothing.
fn check_limits(name: &str, limits: &KeyLimits) -> anyhow::Result<()> {
    if limits.models.iter().any(|m| m.is_empty()) {
        bail!("[server.api_keys] {name}: models has an empty prefix, which would allow every model");
    }
    if limits.providers.iter().any(|p| p.is_empty()) {
        bail!("[server.api_keys] {name}: providers has an empty name");
    }
    for (setting, budget) in [("budget_usd", limits.budget_usd), ("daily_budget_usd", limits.daily_budget_usd)] {
        if let Some(budget) = budget
            && !(budget.is_finite() && budget >= 0.0)
        {
            bail!("[server.api_keys] {name}: {setting} must be a number of dollars, 0 or more");
        }
    }
    if limits.requests_per_min == Some(0) {
        bail!("[server.api_keys] {name}: requests_per_min = 0 would refuse every request");
    }
    Ok(())
}

/// Whether `presented` is `expected`, taking as long to say no whichever
/// byte differs, so a client can't learn the key a byte at a time from how
/// quickly it's turned away. (It can learn its length.)
fn keys_match(presented: &str, expected: &str) -> bool {
    let (presented, expected) = (presented.as_bytes(), expected.as_bytes());
    presented.len() == expected.len()
        && std::hint::black_box(presented.iter().zip(expected).fold(0u8, |diff, (a, b)| diff | (a ^ b))) == 0
}

/// How long the hub's keys are trusted before they're fetched again, so a
/// key the hub has dropped stops working here too.
const JWKS_MAX_AGE: Duration = Duration::from_secs(10 * 60);
/// The soonest the keys are fetched again, however many tokens name a key
/// the router hasn't seen — or however long the hub has been unreachable.
const JWKS_MIN_REFETCH: Duration = Duration::from_secs(30);
/// How long keys fetched once go on being used while the hub can't be
/// reached. After that every token is refused until it answers again.
const JWKS_MAX_STALE: Duration = Duration::from_secs(60 * 60);
/// How long a fetch of the hub's keys may take.
const JWKS_TIMEOUT: Duration = Duration::from_secs(5);

/// Checks kith access tokens (spec §3.5) against a hub's published keys.
struct KithVerifier {
    issuer: String,
    audience: String,
    /// `None` means any subject the hub signs for (`subjects = ["*"]`).
    subjects: Option<HashSet<String>>,
    jwks_url: String,
    client: reqwest::Client,
    state: Mutex<JwksState>,
    /// Held while fetching, so a burst of requests makes one fetch.
    fetching: tokio::sync::Mutex<()>,
    /// Set with `sessions = true`: device-signed session tokens.
    sessions: Option<Sessions>,
}

/// How long a replayed key event log is trusted before it's fetched again,
/// so a device the DID revokes is shut out within this.
const KEL_MAX_AGE: Duration = Duration::from_secs(60);

/// Session tokens a DID's own device signs (kith spec §3.3): the grant's
/// device must be active in the DID's key event log, replayed here.
struct Sessions {
    /// With `{did}` in it.
    kel_url: String,
    kels: Mutex<std::collections::HashMap<String, (Instant, Arc<kith_core::kel::KeyState>)>>,
    /// `jti` → `exp` of tokens already used: each is good once.
    seen: Mutex<std::collections::HashMap<String, i64>>,
}

#[derive(Default)]
struct JwksState {
    keys: Option<Arc<Value>>,
    fetched_at: Option<Instant>,
    attempted_at: Option<Instant>,
}

impl KithVerifier {
    fn new(config: &KithAuthConfig) -> anyhow::Result<Self> {
        let issuer = config.issuer.trim_end_matches('/').to_string();
        if issuer.is_empty() || config.audience.is_empty() {
            bail!("[server.kith] needs both issuer and audience");
        }
        if config.subjects.is_empty() {
            bail!(
                "[server.kith] subjects is empty, so no token would be accepted. List the DIDs whose tokens \
                 may use the router (`kith whoami` shows yours), or [\"*\"] for anyone the hub signs for"
            );
        }
        let subjects = (!config.subjects.iter().any(|s| s == "*")).then(|| config.subjects.iter().cloned().collect());

        let jwks_url = config.jwks_url.clone().unwrap_or_else(|| format!("{issuer}/.well-known/jwks.json"));
        let url = reqwest::Url::parse(&jwks_url).with_context(|| format!("[server.kith] jwks_url \"{jwks_url}\""))?;
        if url.scheme() != "https" && !url.host_str().is_some_and(crate::config::is_loopback) {
            bail!(
                "[server.kith] fetches the hub's keys from {jwks_url}; that has to be https (or this machine), \
                 or whoever is on the network between could swap in keys of their own"
            );
        }

        let sessions = if config.sessions {
            if subjects.is_none() {
                bail!(
                    "[server.kith] sessions = true needs subjects to list DIDs: with [\"*\"] any DID anyone \
                     makes could sign itself in"
                );
            }
            let kel_url = config.kel_url.clone().unwrap_or_else(|| format!("{issuer}/v1/kel/{{did}}"));
            if !kel_url.contains("{did}") {
                bail!("[server.kith] kel_url \"{kel_url}\" has no {{did}} in it");
            }
            let url = reqwest::Url::parse(&kel_url.replace("{did}", "did"))
                .with_context(|| format!("[server.kith] kel_url \"{kel_url}\""))?;
            if url.scheme() != "https" && !url.host_str().is_some_and(crate::config::is_loopback) {
                bail!(
                    "[server.kith] fetches key event logs from {kel_url}; that has to be https (or this machine), \
                     or whoever is on the network between could hold back a revocation"
                );
            }
            Some(Sessions { kel_url, kels: Mutex::default(), seen: Mutex::default() })
        } else {
            None
        };

        let client = reqwest::Client::builder().timeout(JWKS_TIMEOUT).build().context("building the HTTP client")?;
        Ok(KithVerifier {
            sessions,
            issuer,
            audience: config.audience.clone(),
            subjects,
            jwks_url,
            client,
            state: Mutex::new(JwksState::default()),
            fetching: tokio::sync::Mutex::new(()),
        })
    }

    /// The subject of `token`, if it's a token the hub signed for this
    /// router, still in date, for a subject that may use it.
    async fn verify(&self, token: &str) -> Result<String, TokenError> {
        let now = unix_now();
        if let Some(sessions) = &self.sessions
            && token_typ(token).as_deref() == Some(kith_core::session::TYP_SESSION)
        {
            return self.verify_session(sessions, token, now).await;
        }
        let claims = match self.keys(false).await {
            Some(jwks) => match verify_access_token(token, &jwks, &self.issuer, &self.audience, now) {
                // The hub may have a new key since the router last looked.
                Err(TokenError::UnknownKid(_)) => {
                    let jwks = self.keys(true).await.ok_or(TokenError::NoKeys)?;
                    verify_access_token(token, &jwks, &self.issuer, &self.audience, now)?
                }
                other => other?,
            },
            None => return Err(TokenError::NoKeys),
        };
        if claims.act.is_some() {
            // The router has no actions for a delegation's `cap` to narrow,
            // so a delegate would get everything the delegator has.
            return Err(TokenError::Refused("delegated tokens aren't accepted".into()));
        }
        if self.subjects.as_ref().is_some_and(|allowed| !allowed.contains(&claims.sub)) {
            return Err(TokenError::Refused(format!("{} isn't in [server.kith] subjects", claims.sub)));
        }
        Ok(claims.sub)
    }

    /// The DID a device-signed session token speaks for, if its device is
    /// active in the DID's log, both signatures and the times hold, it's
    /// for this router, and it hasn't been used before.
    async fn verify_session(&self, sessions: &Sessions, token: &str, now: i64) -> Result<String, TokenError> {
        let did = grant_issuer(token).ok_or_else(|| refused("a session token with no readable grant"))?;
        if !self.subjects.as_ref().is_some_and(|allowed| allowed.contains(&did)) {
            return Err(refused(format!("{did} isn't in [server.kith] subjects")));
        }
        let state = self.key_state(sessions, &did).await?;
        let mut resolver = std::collections::HashMap::new();
        resolver.insert(did.clone(), (*state).clone());
        let chain = kith_core::session::verify_session_token(token, &self.audience, &resolver, now).map_err(refused)?;
        let jti = chain.claims["jti"].as_str().ok_or_else(|| refused("a session token with no jti"))?;
        let exp = chain.claims["exp"].as_i64().unwrap_or(now);
        let mut seen = sessions.seen.lock().unwrap();
        seen.retain(|_, until| *until + LEEWAY > now);
        if seen.insert(format!("{did} {jti}"), exp).is_some() {
            return Err(refused("that session token was already used"));
        }
        Ok(chain.did)
    }

    /// `did`'s key state, replayed from its log, fetched again once it's
    /// older than [`KEL_MAX_AGE`].
    async fn key_state(&self, sessions: &Sessions, did: &str) -> Result<Arc<kith_core::kel::KeyState>, TokenError> {
        if let Some((at, st)) = sessions.kels.lock().unwrap().get(did)
            && at.elapsed() < KEL_MAX_AGE
        {
            return Ok(st.clone());
        }
        let url = sessions.kel_url.replace("{did}", did);
        let fetched: anyhow::Result<Vec<kith_core::kel::Event>> =
            async { Ok(self.client.get(&url).send().await?.error_for_status()?.json().await?) }.await;
        let events = fetched.map_err(|e| refused(format!("fetching {did}'s key event log: {e:#}")))?;
        let st = kith_core::kel::verify_log(&events, &kith_core::keys::VerifyOptions::default()).map_err(refused)?;
        if st.did != did {
            return Err(refused(format!("the log fetched for {did} is {}'s", st.did)));
        }
        let st = Arc::new(st);
        sessions.kels.lock().unwrap().insert(did.to_string(), (Instant::now(), st.clone()));
        Ok(st)
    }

    /// The hub's keys, fetched again first if they're older than
    /// [`JWKS_MAX_AGE`] — or if `unknown_kid`, a token named a key they
    /// don't have — and the last attempt was over [`JWKS_MIN_REFETCH`] ago.
    /// `None` until a fetch succeeds, and once the last success is older
    /// than [`JWKS_MAX_STALE`].
    async fn keys(&self, unknown_kid: bool) -> Option<Arc<Value>> {
        if self.should_fetch(unknown_kid) {
            let _fetching = self.fetching.lock().await;
            // Another request may have fetched while this one waited.
            if self.should_fetch(unknown_kid) {
                self.state.lock().unwrap().attempted_at = Some(Instant::now());
                match self.fetch().await {
                    Ok(keys) => {
                        let mut state = self.state.lock().unwrap();
                        state.keys = Some(Arc::new(keys));
                        state.fetched_at = Some(Instant::now());
                    }
                    Err(err) => tracing::warn!("fetching the kith hub's keys from {}: {err:#}", self.jwks_url),
                }
            }
        }
        let state = self.state.lock().unwrap();
        state.keys.clone().filter(|_| state.fetched_at.is_some_and(|at| at.elapsed() < JWKS_MAX_STALE))
    }

    fn should_fetch(&self, unknown_kid: bool) -> bool {
        let state = self.state.lock().unwrap();
        if state.attempted_at.is_some_and(|at| at.elapsed() < JWKS_MIN_REFETCH) {
            return false;
        }
        match state.fetched_at {
            None => true,
            Some(at) => unknown_kid || at.elapsed() >= JWKS_MAX_AGE,
        }
    }

    async fn fetch(&self) -> anyhow::Result<Value> {
        let jwks: Value = self.client.get(&self.jwks_url).send().await?.error_for_status()?.json().await?;
        if !jwks["keys"].is_array() {
            bail!("the response has no \"keys\" list");
        }
        Ok(jwks)
    }
}

/// A compact JWS's header `typ`, unverified: only to pick how to check it.
fn token_typ(token: &str) -> Option<String> {
    let header: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(token.split('.').next()?).ok()?).ok()?;
    header["typ"].as_str().map(String::from)
}

/// The DID a session token's `kith_grant` names, unverified: only to find
/// whose log to replay, which then verifies everything.
fn grant_issuer(token: &str) -> Option<String> {
    let header: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(token.split('.').next()?).ok()?).ok()?;
    let grant = header["kith_grant"].as_str()?;
    let claims: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(grant.split('.').nth(1)?).ok()?).ok()?;
    claims["iss"].as_str().map(String::from)
}

fn unix_now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

#[derive(Debug, thiserror::Error)]
enum TokenError {
    #[error("signed with key {0:?}, which the hub doesn't publish")]
    UnknownKid(String),
    #[error("the hub's keys haven't been fetched")]
    NoKeys,
    #[error("{0}")]
    Refused(String),
}

fn refused(reason: impl std::fmt::Display) -> TokenError {
    TokenError::Refused(reason.to_string())
}

/// Seconds of clock difference allowed between the hub and the router.
const LEEWAY: i64 = 60;

/// The claims of a kith access token the router reads, or checks the shape
/// of by deserializing them (spec §3.5).
#[derive(Debug, Deserialize)]
struct AccessClaims {
    iss: String,
    /// One string: a list of audiences doesn't deserialize, as it mustn't.
    aud: String,
    sub: String,
    iat: i64,
    exp: i64,
    jti: String,
    aal: u8,
    #[serde(default)]
    org: Option<String>,
    #[serde(default)]
    pol: Option<PolicyRef>,
    /// Set on a delegated token: who is acting for `sub`.
    #[serde(default)]
    act: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct PolicyRef {
    root: String,
    /// Checked only by deserializing: an integer of 0 or more.
    #[allow(dead_code)]
    rev: u64,
}

/// Checks `token` as a kith resource server must (spec §3.5), the same way
/// kith-core's `token::verify_access_token` does: `typ` `at+jwt`, EdDSA, a
/// `kid` in `jwks` whose key verifies the signature, `iss` and a single
/// `aud`, the required claims and their types, and the times with
/// [`LEEWAY`]. `testdata/kith-token-vectors.json` is kith's shared set of
/// cases, which the tests run.
fn verify_access_token(
    token: &str,
    jwks: &Value,
    issuer: &str,
    audience: &str,
    now: i64,
) -> Result<AccessClaims, TokenError> {
    let mut parts = token.split('.');
    let (Some(header_b64), Some(claims_b64), Some(signature_b64), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(refused("not a compact JWS"));
    };
    let header: Value =
        serde_json::from_slice(&b64u_decode(header_b64)?).map_err(|e| refused(format!("header: {e}")))?;

    // RFC 7515 §4.1.9: media types ignore case, and "application/" may be left off.
    let typ = header["typ"].as_str().unwrap_or_default().to_ascii_lowercase();
    if typ.strip_prefix("application/").unwrap_or(&typ) != "at+jwt" {
        return Err(refused("typ isn't at+jwt"));
    }
    if header["alg"] != "EdDSA" {
        return Err(refused("alg isn't EdDSA"));
    }
    let kid = header["kid"].as_str().filter(|k| !k.is_empty()).ok_or_else(|| refused("no kid"))?;
    let jwk = jwks["keys"]
        .as_array()
        .and_then(|keys| keys.iter().find(|k| k["kid"] == kid))
        .ok_or_else(|| TokenError::UnknownKid(kid.to_string()))?;

    let key = ed25519_key(jwk)?;
    let signature = ed25519_dalek::Signature::from_slice(&b64u_decode(signature_b64)?)
        .map_err(|_| refused("the signature isn't an Ed25519 signature"))?;
    key.verify_strict(format!("{header_b64}.{claims_b64}").as_bytes(), &signature)
        .map_err(|_| refused("the signature doesn't verify"))?;

    let claims: Value =
        serde_json::from_slice(&b64u_decode(claims_b64)?).map_err(|e| refused(format!("claims: {e}")))?;
    let nbf = match claims.get("nbf") {
        None => None,
        Some(nbf) => Some(nbf.as_i64().ok_or_else(|| refused("nbf isn't a number"))?),
    };
    let claims: AccessClaims = serde_json::from_value(claims).map_err(|e| refused(format!("claims: {e}")))?;

    if claims.iss != issuer || claims.aud != audience {
        return Err(refused(format!("minted by {} for {}", claims.iss, claims.aud)));
    }
    if claims.sub.is_empty() || claims.jti.is_empty() {
        return Err(refused("sub or jti is empty"));
    }
    if !(1..=3).contains(&claims.aal) {
        return Err(refused("aal isn't 1, 2 or 3"));
    }
    if claims.org.as_deref() == Some("")
        || (claims.pol.is_some() && claims.org.is_none())
        || claims.pol.as_ref().is_some_and(|p| p.root.is_empty())
    {
        return Err(refused("org is empty, or pol has no org or no root"));
    }
    // Claim times are signed but not trusted: saturate rather than overflow.
    // RFC 7519: now must be before exp, so a token is expired once exp +
    // leeway is reached.
    if claims.exp.saturating_add(LEEWAY) <= now
        || claims.iat.saturating_sub(LEEWAY) > now
        || nbf.is_some_and(|nbf| nbf.saturating_sub(LEEWAY) > now)
    {
        return Err(refused("expired, or not valid yet"));
    }
    Ok(claims)
}

/// The Ed25519 key a JWK holds (`kty` `OKP`, `crv` `Ed25519`).
fn ed25519_key(jwk: &Value) -> Result<ed25519_dalek::VerifyingKey, TokenError> {
    if jwk["kty"] != "OKP" || jwk["crv"] != "Ed25519" {
        return Err(refused("the hub's key isn't an Ed25519 key"));
    }
    let x = jwk["x"].as_str().ok_or_else(|| refused("the hub's key has no x"))?;
    let bytes: [u8; 32] = b64u_decode(x)?.try_into().map_err(|_| refused("the hub's key isn't 32 bytes"))?;
    ed25519_dalek::VerifyingKey::from_bytes(&bytes).map_err(|_| refused("the hub's key isn't a valid point"))
}

/// Unpadded base64url, tolerating trailing `=` as kith-core does.
fn b64u_decode(segment: &str) -> Result<Vec<u8>, TokenError> {
    URL_SAFE_NO_PAD.decode(segment.trim_end_matches('=')).map_err(|_| refused("not base64url"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use indexmap::IndexMap;
    use serde_json::json;

    fn limited(name: &str, limits: crate::config::KeyLimits) -> ServerConfig {
        ServerConfig {
            api_keys: [(name.to_string(), crate::config::ApiKeyEntry::Limited(limits))].into_iter().collect(),
            ..ServerConfig::default()
        }
    }

    #[test]
    fn limits_are_looked_up_by_key_name_and_checked_at_startup() {
        use crate::config::KeyLimits;
        let lt = KeyLimits { env: "LT".into(), providers: vec!["anthropic".into()], ..KeyLimits::default() };
        let auth = Auth::from_config(&limited("lt", lt.clone()), |_| Some("s".into())).unwrap();
        assert_eq!(auth.limits("lt").as_deref(), Some(&lt));
        assert!(auth.limits("nobody").is_none());
        assert_eq!(auth.limited_providers().collect::<Vec<_>>(), [("lt", "anthropic")]);
        assert!(auth.describe()[0].contains("lt (limited)"));

        // A plain key has no limits to look up.
        let plain = Auth::from_config(&server(Some("ROUTER_API_KEY"), &[]), |_| Some("s".into())).unwrap();
        assert!(plain.limits(DEFAULT_KEY_NAME).is_none());

        for bad in [
            KeyLimits { env: "LT".into(), models: vec![String::new()], ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), providers: vec![String::new()], ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), budget_usd: Some(-1.0), ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), budget_usd: Some(f64::NAN), ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), daily_budget_usd: Some(-0.5), ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), daily_budget_usd: Some(f64::INFINITY), ..KeyLimits::default() },
            KeyLimits { env: "LT".into(), requests_per_min: Some(0), ..KeyLimits::default() },
        ] {
            assert!(Auth::from_config(&limited("lt", bad.clone()), |_| Some("s".into())).is_err(), "{bad:?}");
        }
        let err = Auth::from_config(
            &limited("lt", KeyLimits { env: "LT".into(), daily_budget_usd: Some(-1.0), ..KeyLimits::default() }),
            |_| Some("s".into()),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("daily_budget_usd"), "{err}");

        // A daily budget alone makes the key limited, so its limits are looked up.
        let daily = KeyLimits { env: "LT".into(), daily_budget_usd: Some(1.0), ..KeyLimits::default() };
        let auth = Auth::from_config(&limited("lt", daily.clone()), |_| Some("s".into())).unwrap();
        assert_eq!(auth.limits("lt").as_deref(), Some(&daily));
    }

    fn server(api_key_env: Option<&str>, api_keys: &[(&str, &str)]) -> ServerConfig {
        ServerConfig {
            api_key_env: api_key_env.map(str::to_string),
            api_keys: api_keys
                .iter()
                .map(|(n, v)| (n.to_string(), crate::config::ApiKeyEntry::Env(v.to_string())))
                .collect::<IndexMap<_, _>>(),
            ..ServerConfig::default()
        }
    }

    fn env(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let vars: Vec<(String, String)> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |name| vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
    }

    #[test]
    fn keys_match_only_the_same_key() {
        assert!(keys_match("secret123", "secret123"));
        assert!(!keys_match("secret124", "secret123"));
        assert!(!keys_match("secret12", "secret123"));
        assert!(!keys_match("", "secret123"));
    }

    #[tokio::test]
    async fn each_key_authenticates_as_its_name() {
        let config = server(Some("ROUTER_API_KEY"), &[("laptop", "LAPTOP_KEY"), ("ci", "CI_KEY")]);
        let auth = Auth::from_config(&config, env(&[("ROUTER_API_KEY", "k0"), ("LAPTOP_KEY", "k1"), ("CI_KEY", "k2")]))
            .unwrap();

        assert!(auth.is_enabled());
        assert_eq!(auth.authenticate("k0").await.as_deref(), Some(DEFAULT_KEY_NAME));
        assert_eq!(auth.authenticate("k1").await.as_deref(), Some("laptop"));
        assert_eq!(auth.authenticate("k2").await.as_deref(), Some("ci"));
        assert_eq!(auth.authenticate("k3").await, None);
        assert_eq!(auth.authenticate("").await, None);
    }

    #[test]
    fn a_key_whose_variable_is_unset_or_empty_stops_startup() {
        let config = server(None, &[("laptop", "LAPTOP_KEY")]);
        let unset = Auth::from_config(&config, env(&[])).err().unwrap().to_string();
        assert!(unset.contains("[server.api_keys] laptop = \"LAPTOP_KEY\""), "{unset}");
        assert!(unset.contains("not set"), "{unset}");

        // An empty key would let in a client that sends an empty one.
        let empty = Auth::from_config(&config, env(&[("LAPTOP_KEY", "")])).err().unwrap().to_string();
        assert!(empty.contains("empty"), "{empty}");

        let config = server(Some("ROUTER_API_KEY"), &[]);
        let unset = Auth::from_config(&config, env(&[])).err().unwrap().to_string();
        assert!(unset.contains("[server] api_key_env = \"ROUTER_API_KEY\""), "{unset}");
    }

    #[test]
    fn two_clients_cant_share_a_key_or_a_name() {
        let config = server(None, &[("laptop", "A"), ("ci", "B")]);
        let shared = Auth::from_config(&config, env(&[("A", "same"), ("B", "same")])).err().unwrap().to_string();
        assert!(shared.contains("same key as \"laptop\""), "{shared}");

        let config = server(Some("A"), &[(DEFAULT_KEY_NAME, "B")]);
        let named = Auth::from_config(&config, env(&[("A", "k1"), ("B", "k2")])).err().unwrap().to_string();
        assert!(named.contains("already a key named \"default\""), "{named}");
    }

    #[test]
    fn no_credentials_means_disabled() {
        let auth = Auth::from_config(&ServerConfig::default(), env(&[])).unwrap();
        assert!(!auth.is_enabled());
    }

    fn kith_config(issuer: &str, subjects: &[&str]) -> KithAuthConfig {
        KithAuthConfig {
            issuer: issuer.to_string(),
            audience: "api://llm-router".to_string(),
            jwks_url: None,
            subjects: subjects.iter().map(|s| s.to_string()).collect(),
            sessions: false,
            kel_url: None,
        }
    }

    #[test]
    fn kith_needs_subjects_and_a_safe_jwks_url() {
        let err = KithVerifier::new(&kith_config("https://hub.example", &[])).err().unwrap().to_string();
        assert!(err.contains("subjects is empty"), "{err}");

        let err = KithVerifier::new(&kith_config("http://hub.example", &["did:kith:ada"])).err().unwrap().to_string();
        assert!(err.contains("has to be https"), "{err}");

        for issuer in ["https://hub.example", "http://localhost:7070", "http://127.0.0.1:7070", "http://[::1]:7070"] {
            let verifier = KithVerifier::new(&kith_config(issuer, &["did:kith:ada"])).unwrap();
            assert!(verifier.jwks_url.ends_with("/.well-known/jwks.json"), "{issuer}");
        }
        let verifier = KithVerifier::new(&kith_config("https://hub.example/", &["*"])).unwrap();
        assert_eq!(verifier.jwks_url, "https://hub.example/.well-known/jwks.json");
        assert!(verifier.subjects.is_none());
    }

    /// kith's shared access-token vectors (`spec/test-vectors/tokens.json`
    /// in github.com/CarterCole/kith, Apache-2.0), which every
    /// implementation of spec §3.5 runs.
    #[test]
    fn kith_shared_token_vectors() {
        let vectors: Value = serde_json::from_str(include_str!("../testdata/kith-token-vectors.json")).unwrap();
        assert_eq!(vectors["leeway"], LEEWAY);
        let (issuer, audience) = (vectors["issuer"].as_str().unwrap(), vectors["audience"].as_str().unwrap());
        let now = vectors["now"].as_i64().unwrap();

        let cases = vectors["cases"].as_array().unwrap();
        assert!(cases.len() > 50);
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let result = verify_access_token(case["token"].as_str().unwrap(), &vectors["jwks"], issuer, audience, now);
            assert_eq!(result.is_ok(), case["valid"].as_bool().unwrap(), "{name}: {result:?}");
            if let Ok(claims) = result {
                let want = &case["claims"];
                assert_eq!(claims.sub, want["sub"].as_str().unwrap(), "{name}");
                assert_eq!(claims.jti, want["jti"].as_str().unwrap(), "{name}");
                assert_eq!(Some(claims.aal as u64), want["aal"].as_u64(), "{name}");
                assert_eq!(claims.org.as_deref(), want["org"].as_str(), "{name}");
            }
        }
    }

    /// Signs kith-shaped access tokens with a fixed Ed25519 key, for tests
    /// that stand up a hub.
    pub(crate) struct TestHub {
        key: ed25519_dalek::SigningKey,
        pub kid: String,
    }

    impl TestHub {
        pub(crate) fn new(seed: u8, kid: &str) -> Self {
            TestHub { key: ed25519_dalek::SigningKey::from_bytes(&[seed; 32]), kid: kid.to_string() }
        }

        pub(crate) fn jwks(&self) -> Value {
            let x = URL_SAFE_NO_PAD.encode(self.key.verifying_key().as_bytes());
            json!({"keys": [{"kty": "OKP", "crv": "Ed25519", "x": x, "kid": self.kid, "alg": "EdDSA", "use": "sig"}]})
        }

        /// A token for `audience` from `issuer`, issued now with `extra`
        /// claims merged over the defaults.
        pub(crate) fn token(&self, issuer: &str, audience: &str, sub: &str, extra: Value) -> String {
            use ed25519_dalek::Signer;
            let now = unix_now();
            let mut claims = json!({
                "iss": issuer, "aud": audience, "sub": sub, "iat": now, "exp": now + 900, "jti": format!("jti-{now}"),
                "aal": 2, "amr": ["hwk"],
            });
            for (k, v) in extra.as_object().unwrap() {
                claims[k] = v.clone();
            }
            let header = json!({"typ": "at+jwt", "alg": "EdDSA", "kid": self.kid});
            let input = format!(
                "{}.{}",
                URL_SAFE_NO_PAD.encode(header.to_string()),
                URL_SAFE_NO_PAD.encode(claims.to_string())
            );
            let signature = self.key.sign(input.as_bytes());
            format!("{input}.{}", URL_SAFE_NO_PAD.encode(signature.to_bytes()))
        }
    }

    /// Serves `jwks` at `/.well-known/jwks.json` on a free local port and
    /// returns the hub's base URL.
    pub(crate) async fn serve_hub(jwks: Value) -> String {
        let app = axum::Router::new()
            .route("/.well-known/jwks.json", axum::routing::get(move || async move { axum::Json(jwks) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    #[tokio::test]
    async fn a_kith_token_authenticates_as_its_subject() {
        let hub = TestHub::new(7, "k1");
        let issuer = serve_hub(hub.jwks()).await;
        let config = ServerConfig { kith: Some(kith_config(&issuer, &["did:kith:host"])), ..ServerConfig::default() };
        let auth = Auth::from_config(&config, env(&[])).unwrap();
        assert!(auth.is_enabled());

        let aud = "api://llm-router";
        let good = hub.token(&issuer, aud, "did:kith:host", json!({}));
        assert_eq!(auth.authenticate(&good).await.as_deref(), Some("did:kith:host"));

        // Someone else the hub signs for.
        assert_eq!(auth.authenticate(&hub.token(&issuer, aud, "did:kith:mallory", json!({}))).await, None);
        // Minted for another service.
        assert_eq!(auth.authenticate(&hub.token(&issuer, "api://invoices", "did:kith:host", json!({}))).await, None);
        // Out of date: a token copied out of a VM's memory stops working.
        let now = unix_now();
        let expired = hub.token(&issuer, aud, "did:kith:host", json!({"iat": now - 1000, "exp": now - 100}));
        assert_eq!(auth.authenticate(&expired).await, None);
        // A delegate acting for the subject.
        let delegated = hub.token(&issuer, aud, "did:kith:host", json!({"act": {"sub": "did:kith:vm"}}));
        assert_eq!(auth.authenticate(&delegated).await, None);
        // Signed by a key the hub doesn't publish.
        let forged = TestHub::new(8, "k1").token(&issuer, aud, "did:kith:host", json!({}));
        assert_eq!(auth.authenticate(&forged).await, None);
    }

    // ── device-signed session tokens (kith §3.3) ──

    use kith_core::kel::{Device, DeviceKind, Event, EventBody, KeyState, new_inception, next_event, verify_log};
    use kith_core::keys::{KeyType, LocalSigner, VerifyOptions};
    use kith_core::policy::SignerPolicy;
    use kith_core::session::{DeviceSigner, SessionKey};

    /// A being's identity: a manage key, and one `agent` device (its body).
    struct Being {
        manage: LocalSigner,
        body: LocalSigner,
        log: Vec<Event>,
    }

    fn agent_device(id: &str, key: &LocalSigner) -> Device {
        Device {
            id: id.into(),
            key: key.id.clone(),
            name: id.into(),
            kind: DeviceKind::Agent,
            aal: 1,
            caps: vec!["session".into()],
            rp_id: None,
            xkey: None,
        }
    }

    impl Being {
        fn new() -> Self {
            let manage = LocalSigner::generate(KeyType::Ed25519);
            let body = LocalSigner::generate(KeyType::Ed25519);
            let next = SignerPolicy::single(&LocalSigner::generate(KeyType::Ed25519).id);
            let mut inc = new_inception(SignerPolicy::single(&manage.id), &next, vec![agent_device("mac", &body)]);
            inc.sign(&manage).unwrap();
            inc.sign(&body).unwrap();
            Being { manage, body, log: vec![inc] }
        }
        fn state(&self) -> KeyState {
            verify_log(&self.log, &VerifyOptions::default()).unwrap()
        }
        /// The jump: a new body joins, the old one is revoked.
        fn jump(&mut self) -> LocalSigner {
            let pi = LocalSigner::generate(KeyType::Ed25519);
            let mut add = next_event(&self.state(), EventBody::AddDevice { device: agent_device("zeroflip", &pi) });
            add.sign(&self.manage).unwrap();
            add.sign(&pi).unwrap();
            self.log.push(add);
            let mut rev = next_event(&self.state(), EventBody::RevokeDevice { device_id: "mac".into(), reason: None });
            rev.sign(&self.manage).unwrap();
            self.log.push(rev);
            pi
        }
        fn token(&self, device: &str, key: &LocalSigner, aud: &str) -> String {
            let st = self.state();
            let dev = st.device(device).unwrap().clone();
            let sk = SessionKey::create(&st.did, &dev, DeviceSigner::Key(&key.secret), 3600).unwrap();
            sk.session_token(aud, json!({})).unwrap()
        }
    }

    async fn serve_kels(logs: Arc<Mutex<std::collections::HashMap<String, Vec<Event>>>>) -> String {
        let app = axum::Router::new().route(
            "/v1/kel/{did}",
            axum::routing::get(move |axum::extract::Path(did): axum::extract::Path<String>| {
                let logs = logs.clone();
                async move {
                    match logs.lock().unwrap().get(&did) {
                        Some(log) => Ok(axum::Json(json!(log))),
                        None => Err(axum::http::StatusCode::NOT_FOUND),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    fn sessions_auth(issuer: &str, subjects: &[&str]) -> Auth {
        let mut kith = kith_config(issuer, subjects);
        kith.sessions = true;
        Auth::from_config(&ServerConfig { kith: Some(kith), ..ServerConfig::default() }, env(&[])).unwrap()
    }

    #[tokio::test]
    async fn a_device_signed_session_token_speaks_for_its_did_once() {
        let being = Being::new();
        let did = being.state().did;
        let logs = Arc::new(Mutex::new(std::collections::HashMap::from([(did.clone(), being.log.clone())])));
        let issuer = serve_kels(logs).await;
        let auth = sessions_auth(&issuer, &[&did]);
        let aud = "api://llm-router";

        let tok = being.token("mac", &being.body, aud);
        assert_eq!(auth.authenticate(&tok).await.as_deref(), Some(did.as_str()));
        assert_eq!(auth.authenticate(&tok).await, None, "a session token is good once");
        assert_eq!(auth.authenticate(&being.token("mac", &being.body, "api://invoices")).await, None);

        // A DID the router wasn't told about, however well it signs.
        let stranger = Being::new();
        assert_eq!(auth.authenticate(&stranger.token("mac", &stranger.body, aud)).await, None);
    }

    #[tokio::test]
    async fn after_a_jump_the_new_body_gets_in_and_the_old_one_is_shut_out() {
        let mut being = Being::new();
        let did = being.state().did;
        let logs = Arc::new(Mutex::new(std::collections::HashMap::from([(did.clone(), being.log.clone())])));
        let issuer = serve_kels(logs.clone()).await;
        let aud = "api://llm-router";
        let old = being.token("mac", &being.body, aud);

        let pi = being.jump();
        logs.lock().unwrap().insert(did.clone(), being.log.clone());
        let auth = sessions_auth(&issuer, &[&did]); // a fresh router: no log cached
        assert_eq!(auth.authenticate(&being.token("zeroflip", &pi, aud)).await.as_deref(), Some(did.as_str()));
        assert_eq!(auth.authenticate(&old).await, None, "the revoked body's token");
    }

    #[test]
    fn sessions_need_listed_dids_and_a_safe_log_url() {
        let mut kith = kith_config("https://hub.example", &["*"]);
        kith.sessions = true;
        let err = KithVerifier::new(&kith).err().unwrap().to_string();
        assert!(err.contains("needs subjects to list DIDs"), "{err}");

        let mut kith = kith_config("https://hub.example", &["did:kith:ada"]);
        kith.sessions = true;
        kith.kel_url = Some("http://hub.example/v1/kel/{did}".into());
        let err = KithVerifier::new(&kith).err().unwrap().to_string();
        assert!(err.contains("has to be https"), "{err}");

        kith.kel_url = None;
        let v = KithVerifier::new(&kith).unwrap();
        assert_eq!(v.sessions.unwrap().kel_url, "https://hub.example/v1/kel/{did}");
    }
}
