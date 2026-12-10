# Routers

`src/router.rs` resolves a request's `model` (plus any
[classifier](classifiers.md) tags) to a provider and a final model name,
by walking the `routers` chain from `config.toml` **in order**. Each rule
either:

- **resolves** the request — returns a provider name and a (possibly
  rewritten) model name, ending the chain, or
- **passes through** — returns nothing, so the next rule gets a chance.

If no rule resolves the request, the call fails with `400 Bad Request`
("no provider configured for model '...'"). A `fallback` rule (see below)
is a sensible chain terminator that always resolves, as long as at least one
provider is configured.

This entirely replaces the older `routes` + `default_providers` /
`routing.quality_bias` config shape — there is now just one ordered list,
`routers`.

## Bypassing the chain: `forced_provider`

Three things can send a request straight to one named provider, with the
model left unchanged and the `routers` chain (and failover) skipped:

- the client, with an `x-router-provider: <provider name>` request header —
  for a client that knows exactly which provider and model it wants, without
  changing the routing everyone else gets. An unknown provider (or one whose
  API key isn't set) gets `400`.
- an API key limited to a single provider (`providers = ["anthropic"]` in
  `[server.api_keys]` — see [security.md](security.md#limits-per-key)).
- a [plugin](plugins.md) (e.g. `pareto-router`), by setting
  `ChatRequest.forced_provider` during its `pre_request` hook.

This works for streaming and non-streaming requests alike.

## Rule types

Each entry in `routers` is a table with a `type` field selecting the
variant below.

### `prefix`

Matches if `model` starts with `model_prefix`. Optionally rewrites the model
name before forwarding — useful for local servers (like `llama-server`) that
ignore the `model` field but still want a recognizable name in routing config
and logs.

```toml
[[routers]]
type = "prefix"
model_prefix = "local/"
provider = "local-llama"
rewrite_model = "local-model"
```

### `tag`

Matches if `tag` is among the tags a [classifier](classifiers.md) assigned to
this request (`ChatRequest.tags`). This is how classifier output drives
routing — e.g. send anything the `keyword` classifier tagged `"vision"` to a
multimodal model, regardless of what model name the client asked for.

```toml
[[routers]]
type = "tag"
tag = "vision"
provider = "openai"
rewrite_model = "gpt-4o"
```

### `cev`

Routes to the model the [`cev` classifier](classifiers.md#cev) picked for
this request (in `ChatRequest.routes`): both the provider and the model name
come from the pick. Passes through if there is no pick — the classifier is
disabled, unreachable or timed out — or if its confidence is below
`min_confidence` (default `0`; confidence runs from 0, every model equally
likely, to 1, certain).

```toml
[[routers]]
type = "cev"
min_confidence = 0.25
```

Rules before it in the chain win over the pick, so put explicit ones like
`prefix` first; rules after it handle what cev was unsure of.

### `llm`

Routes to the model the [`llm` classifier](classifiers.md#llm) picked for
this request: both the provider and the model name come from the pick.
Passes through if there is no pick — the classifier is disabled, failed,
timed out, or answered with something that isn't one of its `models`.

```toml
[[routers]]
type = "llm"
```

As with `cev`, rules before it win over the pick — e.g. a `prefix` rule that
sends `claude-*` requests straight to Anthropic, so clients can still ask
for a model by name. With both classifiers enabled (`llm` in
`mode = "teacher"`), each rule acts on its own classifier's pick, so a
`cev` rule with a `min_confidence` followed by an `llm` rule sends llm what
cev is unsure of (see [learning from `llm`](classifiers.md#learning-from-llm)).

### `price`

Picks the candidate provider with the lowest cost for the requested model. Cost is the model's discovered price (3:1 input:output blend) when discovery reported one, otherwise the provider's `cost_per_1m_tokens`. If
`max_cost_per_1m_tokens` is set, candidates above it are excluded; if that
leaves nothing, this rule passes through. `providers` restricts the
candidate set (default: every configured provider).

```toml
[[routers]]
type = "price"
providers = ["local-llama", "openai"]
max_cost_per_1m_tokens = 10.0
```

### `latency`

Picks the candidate with the lowest `latency_ms`. Providers that don't
declare `latency_ms` are excluded. `max_latency_ms` works like
`max_cost_per_1m_tokens` above.

```toml
[[routers]]
type = "latency"
max_latency_ms = 1000
```

### `throughput`

Picks the candidate with the highest `throughput_tokens_per_sec`. Providers
that don't declare it are excluded. `min_tokens_per_sec` works like the
thresholds above, but candidates *below* it are excluded.

```toml
[[routers]]
type = "throughput"
min_tokens_per_sec = 30
```

### `fallback`

Always resolves (given at least one candidate): ranks candidates by

```text
score = quality_bias * quality - (1 - quality_bias) * cost   # cost as in `price`: discovered per-model price, else cost_per_1m_tokens
```

and picks the highest. `quality_bias` defaults to `0.5`; `0.0` always prefers
the cheapest provider, `1.0` always prefers the highest `quality`. A good
chain terminator.

```toml
[[routers]]
type = "fallback"
quality_bias = 0.5
```

### `discover`

Matches if `model` is one of the models `provider` reports having available,
as discovered at startup via `GET /api/tags` (`format = "ollama"`),
`GET {base_url}/models` (`format = "openai"`, e.g. OpenRouter), or
`GET {base_url}/models` (`format = "anthropic"`, needs the API key) — see
[providers.md](providers.md#model-discovery). If
discovery hasn't run, found nothing, or didn't report `model`, this rule
passes through.

```toml
[[routers]]
type = "discover"
provider = "ollama"
```

Useful for routing requests straight to whatever models are actually pulled
on a local Ollama instance, without hardcoding model names in `routers`.

### `random`

Always resolves: picks a provider at random from `providers` (or all configured
providers if `providers` is empty). Useful for load-balancing across equivalent
local models or for A/B testing.

```toml
[[routers]]
type = "random"
providers = ["ollama", "local-llama"]   # omit to include every provider
```

If you want to randomize across specific **(provider, model) pairs** rather than
just providers, use `candidates`. Each candidate is picked with equal probability:

```toml
[[routers]]
type = "random"
candidates = [
  { provider = "local-llama", model = "llama3.2-3b"        },
  { provider = "ollama",      model = "llama3.1:8b"        },
  { provider = "ollama",      model = "deepseek-r1:latest" },
  { provider = "ollama",      model = "gemma3:latest"      },
]
```

When `candidates` is set, `providers` and `rewrite_model` are ignored.

## Provider fields used by routers

These fields on `[[providers]]` entries are read by the rules above (and are
otherwise informational):

| Field | Used by |
|---|---|
| `cost_per_1m_tokens` | `price`, `fallback` |
| `quality` | `fallback` |
| `latency_ms` | `latency` |
| `throughput_tokens_per_sec` | `throughput` |

## Runtime failover

After an upstream errors (connection failure, a non-2xx reply other than
400/413/422, or the `request_timeout_secs` deadline, which for a stream is
the deadline for it to open), the router walks the
rule chain again avoiding what failed, up to `[server] failover_attempts`
extra tries (default `2`; `0` fails fast). It avoids just that
provider/model, or the whole provider if it couldn't be reached or rejected
the key. Every rule also skips upstreams the health tracker has ejected,
providers that weren't loaded (a missing API key), and models lacking a
needed capability. See [health.md](health.md). Requests a plugin routed via
`forced_provider` never fail over, and streaming requests only fail over
before the first byte is sent. A stream that dies mid-response is not
retried. Once nothing is left to try, the client gets the last upstream's
error rather than "no provider configured".

## Config validation

At startup the router rejects configs whose rules reference provider names
that don't exist in `[[providers]]` (or that duplicate a provider name), and
logs a warning if the chain has no terminal `fallback`/`random` rule.

## Model listing

`GET /v1/models` returns an OpenAI-shaped list of every model the router can
enumerate: models discovered from providers at startup (Ollama, and OpenAI-format
providers such as OpenRouter, which adds about 480 models), plus
`rewrite_model` targets and `random` candidates named in rules. Models
reachable only through open-ended `prefix` matches can't be enumerated and
won't appear.
