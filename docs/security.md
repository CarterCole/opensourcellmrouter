# Security

By default the router binds `127.0.0.1` and has no inbound auth — fine for
local-only use. A few knobs under `[server]` in `config.toml` control what's
exposed and who can reach it:

```toml
[server]
host        = "127.0.0.1"        # 0.0.0.0 to accept connections from other machines
port        = 8090
api_key_env = "ROUTER_API_KEY"   # omit (and the two tables below) to leave the server unauthenticated
# allowed_hosts         = ["router.lan"]  # host names an unauthenticated router answers to
# allow_unauthenticated = true            # see below; rarely what you want

# [server.api_keys]              # a key per client, named in the request log, optionally limited
# laptop = "ROUTER_KEY_LAPTOP"

# [server.kith]                  # short-lived tokens from a kith hub, e.g. for micro VMs
# issuer   = "https://hub.example"
# audience = "api://llm-router"
# subjects = ["did:kith:…"]
```

Any one credential gets a request in: `api_key_env`'s key, a key from
`[server.api_keys]`, or a kith token. Configure as many as you like.

## `host`

`127.0.0.1` (the default) means only this machine can reach the router.
Set `host = "0.0.0.0"` if you need another machine to reach it — e.g.
pointing [`launch-coding-agent.sh`](../launch-coding-agent.sh) at this
router from a different box. Then you need a credential too (`api_key_env`,
`[server.api_keys]` or `[server.kith]`): the router refuses to start on an
address other machines can reach without one, since
anyone who reached it could spend your providers' credits and read every
request on the dashboard.

If something in front of the router already controls who reaches it — a
reverse proxy that authenticates, or a container whose port is published on
the host's `127.0.0.1` only — set `allow_unauthenticated = true` to start
anyway.

The router speaks plain HTTP. Across a network you don't trust, put it
behind something that terminates TLS (a reverse proxy, or an SSH tunnel),
or the key and every prompt cross the wire in the clear.

## `api_key_env`

Names an environment variable (resolved once at startup, not stored in
`config.toml`) holding a shared secret clients must present. When unset,
every route except `/health` is open to anyone who can reach `host:port`.
When set, every route except `/health` requires the key via one of:

- `Authorization: Bearer <key>`
- `x-api-key: <key>`
- `?api_key=<key>` query parameter (for `/dashboard`, since a browser's
  `EventSource` can't set custom headers — open
  `http://host:port/dashboard?api_key=<key>` directly). The router keeps
  the query string out of its request logs, but the URL still lands in
  your browser history.

A missing or wrong key gets `401 Unauthorized`. The router fails to start
if `api_key_env` is set but the named variable isn't (or is empty), rather
than silently running unauthenticated.

```bash
# .env (loaded by demo.sh, or via EnvironmentFile= in a systemd unit)
ROUTER_API_KEY=<a long random value, e.g. `openssl rand -hex 32`>
```

```bash
curl http://localhost:8090/v1/chat/completions \
  -H 'x-api-key: <ROUTER_API_KEY value>' \
  -H 'content-type: application/json' \
  -d '{"model":"phi3:mini","messages":[{"role":"user","content":"hi"}]}'
```

`opensourcellmrouter watch`, `opensourcellmrouter tui` and
`launch-coding-agent.sh` send `$ROUTER_API_KEY` when it's set. If you're
pointing a coding-agent CLI at the router by hand (see
[`docs/coding-agents.md`](coding-agents.md)), set the tool's own API-key
env var to the same value instead of a dummy placeholder — e.g.
`ANTHROPIC_AUTH_TOKEN=$ROUTER_API_KEY` for Claude Code.

## `[server.api_keys]`

A key per client, so you can tell them apart, replace one without touching
the others, and limit what each may do. Each entry maps a name to the
environment variable holding that client's key:

```toml
[server.api_keys]
laptop = "ROUTER_KEY_LAPTOP"
ci     = "ROUTER_KEY_CI"
```

Clients send their key the same ways as above. The request log and the
dashboard feed record which key let each request in, as `"client":
"laptop"` (`api_key_env`'s key shows as `"default"`). To retire a client,
delete its line and restart. As with `api_key_env`, a variable that's unset
or empty stops the router from starting, and so do two clients sharing a
key.

### Limits per key

Give a key a table instead of a variable name to limit it:

```toml
[server.api_keys]
laptop        = "ROUTER_KEY_LAPTOP"     # no limits
claude-code   = { env = "CLAUDE_CODE_KEY", requests_per_min = 60 }
livetranslate = { env = "ROUTER_KEY_LT", providers = ["anthropic"], models = ["claude-"], budget_usd = 5.0, daily_budget_usd = 1.0 }
```

| field | what it does |
|---|---|
| `env` | the variable holding the key (required) |
| `requests_per_min` | a fixed 60-second window per key; past it, `429` with `Retry-After` |
| `providers` | providers this key's requests may go to. With one, every request goes there with its model unchanged, skipping `routers` and failover. With several, `routers` and failover only pick among them. An `x-router-provider` outside the list gets `403` |
| `models` | model name prefixes the key may ask for, e.g. `["claude-"]`; any other model gets `403` |
| `budget_usd` | dollars the key may spend in total. Each finished request is priced from its provider's `pricing_file` (or `cost_per_1m_tokens`) and added to the key's spend in `[server] key_spend_file` (default `key-spend.json`, kept across restarts). Once spend reaches the budget, the key's requests get `402 Payment Required` |
| `daily_budget_usd` | dollars the key may spend per UTC day, priced and kept like `budget_usd`. Once today's spend reaches it, the key's requests get `429 Too Many Requests` until the next 00:00 UTC (see below) |

A key with `providers`, `models`, `budget_usd` or `daily_budget_usd` only
reaches the chat endpoints (`/v1/chat/completions`, `/v1/messages`,
`/v1/responses`) and `/v1/models`: the passthrough endpoints (embeddings,
images, audio) would bypass its limits, and the dashboard shows every
client's requests. Other paths get `403`.

The spend file records every named key, limited or not, so a budget added
later starts from what that key really spent. To raise a budget, change
`budget_usd` and restart; to start a key over, edit or delete its entry in
the file while the router is stopped. A spend file that exists but can't be
read stops the router from starting rather than give every key its whole
budget back. A misspelled field (e.g. `budget = 5` or `daily_budget = 1`)
also stops it, and so do a negative budget, a `providers` entry that isn't
a configured provider, an empty model prefix, or `requests_per_min = 0`.

Both budgets are checked before each request, against what earlier requests
cost once they finished, so a request already under way is never cut off
and spend can end up a little past a budget.

#### Daily budgets

A day is a UTC day: `daily_budget_usd` resets at 00:00 UTC whatever the
router host's time zone, the same day the providers' `rate_limit` daily
budgets use. A request counts on the day it finishes. The spend file keeps
each key's spend per day next to its total, for the last 31 days:

```json
{
  "keys": { "livetranslate": 0.42 },
  "days": { "2026-11-27": { "livetranslate": 0.12 } }
}
```

A file from a router that predates daily budgets (`keys` only) loads as it
is, with nothing spent today, and an older router reading the new file
ignores `days`. To give a key the rest of today back, delete today's entry
for it while the router is stopped.

The two budgets answer differently, so a client can tell "come back
tomorrow" from "this key is done":

| | total `budget_usd` spent | today's `daily_budget_usd` spent |
|---|---|---|
| status | `402 Payment Required` | `429 Too Many Requests` |
| `error.code` | `budget_spent` | `daily_budget_spent` |
| headers | — | `Retry-After`: seconds to the next 00:00 UTC; `x-should-retry: false` |
| body | `error.message` | `error.message`, and `error.resets_at` (e.g. `2026-11-28T00:00:00Z`) |

A key with both gone gets `402`. `x-should-retry: false` tells the
Anthropic and OpenAI SDKs not to retry the `429`: without it they retry, and
current versions sleep out the whole `Retry-After` first, leaving the call
hanging until midnight. A client that wants to wait can still read
`Retry-After` and come back then. The router's other `429`s
(`requests_per_min`, a provider's `rate_limit`) have no `error.code`.

## `[server.kith]`

Accepts access tokens from a [kith](https://github.com/CarterCole/kith) hub
in place of a key. A kith access token is an RFC 9068 JWT that the hub
signs for one audience, and it expires 15 minutes after it's minted. That
makes it the credential to give a client that can't keep a secret, such as
a micro VM whose memory may leak. Anyone who copies the token out gets a
few minutes against this router and nothing else. The key that mints
tokens never leaves the machine that runs `kith`.

```toml
[server.kith]
issuer   = "https://hub.example"    # the hub; tokens' `iss`
audience = "api://llm-router"       # tokens must be minted for this
subjects = ["did:kith:…"]           # whose tokens get in (`kith whoami` shows your DID)
# jwks_url = "https://hub.example/.well-known/jwks.json"   # the default
```

`subjects` is required. A hub that lets people sign up would otherwise let
anyone with an account in. `["*"]` accepts every subject the hub signs
for. Clients send the token wherever they'd send a key, usually
`Authorization: Bearer <token>`. The log records the token's subject DID as
`client`.

The router checks each token the way kith's spec (§3.5) requires, and it
passes kith's shared token test vectors. It checks:

- the `at+jwt` type and the EdDSA signature, by a key the hub publishes;
- the issuer, and a single audience equal to `audience`;
- the required claims;
- expiry, allowing 60 s of clock difference.

A refused token gets `401` with no reason given. Run the router with
`RUST_LOG=info` to log why (wrong audience, expired, unknown subject, …).
It refuses delegated tokens (ones with an `act` claim). The router has no
actions for a delegation's capabilities to narrow, so a delegate would get
everything the delegator has.

The router fetches the hub's keys from `jwks_url` at startup and every 10
minutes after that. A token signed with a key it hasn't seen triggers a
refetch, at most once every 30 s. If the hub can't be reached, keys already
fetched keep working for an hour; after that every token is refused until
the hub answers again. `jwks_url` must be `https` unless it's on this
machine, or someone on the network could swap in keys of their own.

### Session tokens a device signs itself

With `sessions = true` the router also takes kith session tokens (spec
§3.3) that a listed DID's own device signs, with no hub token. That's for
an agent or a small board that holds its own key but can't reach the hub:
an Ouroboros being living on a bare-metal Pi, say.

```toml
[server.kith]
issuer   = "https://hub.example"
audience = "api://llm-router"
subjects = ["did:kith:…"]      # must list DIDs; "*" is refused with sessions on
sessions = true
# kel_url = "https://hub.example/v1/kel/{did}"   # the default
```

The device signs a grant (`kith-grant+jwt`, at most 24 h) for a session
key, and the session key signs a `kith-session+jwt` for the router's
audience, living at most 5 minutes. The router fetches the DID's key event
log from `kel_url`, replays and verifies it itself, and accepts the token
when the grant's device is active there with the `session` capability,
both signatures and all the times hold, and its `jti` hasn't been used:
each token is good once. The log is fetched again after a minute, so a
revoked device is shut out within a minute.

So the router knows a being by its DID, not by a key. When it moves to
another machine, its log adds the new machine as a device and revokes the
old one, and the router follows without a config change.

### Micro VMs

Mint the token on the host, which holds your kith keys, and hand the VM
only the token:

```bash
# on the host
TOKEN=$(kith token --aud api://llm-router)
```

Then, inside the VM, point the client at the router with that token as its
key. For Claude Code, that's `ANTHROPIC_BASE_URL=http://<host>:8090` and
`ANTHROPIC_AUTH_TOKEN=$TOKEN`.

The token dies within 15 minutes, so a VM that runs longer needs a fresh
one. Run `kith token` again a few minutes before it expires, and put the
result where the VM reads its key, for example a file on a share or behind
vsock. `kith token` returns its cached token until less than 30 s remain,
so it's cheap to run often. A client that reads its key once at startup
will hold a dead token once that time is up. Claude Code's `apiKeyHelper`
setting runs a command to get its key (say `cat /run/router-token`), so it
can pick up the fresh one.

What this doesn't do:

- **Tell VMs apart.** Every token the host mints carries the host's DID, so
  the log shows that DID for every VM. VMs started while `kith token` is
  returning the same cached token also share that token.
- **Revoke a token early.** Shutting a VM down doesn't end its token. A
  copy works until it expires.
- **Encrypt the connection.** The router speaks plain HTTP. On a host-only
  network between the VM and the host that's usually fine; anywhere else,
  put TLS in front (see `host` above).

## `allowed_hosts`

Without any credential configured, the router answers only requests addressed to
`localhost`, a `*.localhost` name, or an IP address; any other `Host` gets
`403`. That stops a web page you visit from reaching an unauthenticated
router through DNS rebinding (pointing its own domain at `127.0.0.1`).
If you reach an unauthenticated router by another name — one in
`/etc/hosts`, say — list it in `allowed_hosts`. Once a key or `[server.kith]`
is configured, the credential does this job and any host name works.

## What the router keeps

The request log (`[logging]`) and the dashboard feed hold every system
prompt, message and response. A new log file is created readable by its
owner only (`0600`); one created by an older version keeps its mode, so
check it (`chmod 600 logs/requests.jsonl`). `[logging] bodies = false`
keeps prompts and replies out of the file; the dashboard feed still shows
them. The `cev` classifier stores
what it's shown of each request (the system prompt, the latest user
message and its images) in its own database.

## `x-request-id` response header

Every response — success, error, and streaming — carries an `x-request-id`
header: the OTel trace id for that request when
[telemetry](telemetry.md) is enabled (so you can paste it straight into
your tracing backend), or a plain incrementing counter otherwise. It also
matches the `id` used to correlate that request's dashboard event and
JSONL log line.
