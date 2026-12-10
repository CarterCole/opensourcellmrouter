# Upstream health and load balancing

The router keeps a circuit breaker for every **upstream**, a provider plus a
model, and every rule routes only to healthy ones. Together with failover,
that makes the router a health-aware load balancer: a dead model or a
down server stops getting traffic within one request (or one probe), and
gets it back once it recovers.

## What ejects an upstream

| Upstream answered | Treated as | Effect |
|---|---|---|
| 429, 5xx (incl. Cloudflare 524), timeout, unparseable reply | `errors` | counts toward `failure_threshold` failures in a row; then ejected for `base_cooldown_secs` |
| 403, 404, 410 (model retired, not allowed, not found) | `unavailable` | that provider/model ejected for `max_cooldown_secs` at once |
| connection refused / unreachable | `unreachable` | the **whole provider** ejected at once, with backoff |
| 401 (key rejected) | `auth` | the whole provider ejected for `max_cooldown_secs` |
| 400, 413, 422 | `client` | the request's fault: no health effect, and no failover |

When an ejected upstream's cooldown runs out it goes **half-open**: the next
request routed there is a trial. Success restores it; failure ejects it again
with double the cooldown, up to `max_cooldown_secs`.

If health rules out *every* candidate for a request, the router tries one
anyway (logging a warning) rather than failing for certain.

## Active probes (no tokens)

Every `probe_interval_secs` each provider gets one `GET` that costs nothing:
its model list (`/models`, Ollama's `/api/tags`; one entry for Anthropic and
Gemini) or ComfyUI's `/system_stats`. No completion is ever sent. A provider
that can't be reached, times out, or answers 5xx is ejected until a probe
succeeds. Any other answer counts as up, including 401 and 404, because some
OpenAI-compatible hosts don't serve `/models`. Probes can't see whether one
model works; passive checks cover that.

## Failover

`[server] failover_attempts` (default **2**) re-routes a failed request up to
that many times. Each retry avoids what failed: just that provider/model for
`errors`/`unavailable`, the whole provider for `unreachable`/`auth`. So a
retired Cloudflare model fails over to another Cloudflare model, while a down
Ollama skips every Ollama model. Set `0` to fail fast.

When every upstream the rules could pick has failed, the client gets the last
upstream's own reply (its status and error body, or a `502` if it couldn't be
reached), not a `400` "no provider configured". A streamed request that gets
no response headers within `request_timeout_secs` counts as timed out and
fails over too; once a stream has opened, it isn't bounded.

## Routing on measured performance

- The `latency` rule uses each upstream's measured average latency (an EWMA
  of successful requests) and falls back to the configured `latency_ms`.
- `random` with `weighted = true` weights each candidate by recent success
  rate over the square root of its average latency, so fast, reliable
  upstreams get most of the traffic and recovering ones still get some.

```toml
[[routers]]
type = "random"
weighted = true
candidates = [ ... ]
```

## Config

```toml
[health]
enabled             = true  # false: route ignoring health (still measured and reported)
failure_threshold   = 3     # failures in a row before an `errors` ejection
base_cooldown_secs  = 30    # first ejection; doubles on each re-ejection
max_cooldown_secs   = 600   # cap, and the cooldown for 401/403/404/410
probe_interval_secs = 30    # 0 turns probes off
probe_timeout_secs  = 5
```

## Seeing it

- `GET /health/upstreams` (behind the API key): every tracked upstream's
  state, ejection reason, seconds until retry, request/failure counts,
  latency and success rate, and for streamed replies the average time to
  first token (`ttft_ewma_ms`) and output tokens per second
  (`tokens_per_sec_ewma`; see [Speed](#speed)). `model = "*"` is the
  provider-wide entry.
  Tracked from startup: each provider, each `random` candidate, and every
  model discovered on a provider that a `discover` rule routes to. Any other
  model appears after its first request.
- `/dashboard` shows a chip per upstream: green healthy, amber half-open,
  red ejected, with its latency, time to first token and tokens/s.
- OTel metrics (see [telemetry.md](telemetry.md)): `router.upstream.healthy`
  (1 / 0.5 / 0), `router.upstream.latency_ms`, `router.upstream.ttft_ms`,
  `router.upstream.tokens_per_sec`, `router.upstream.ejections{reason}`,
  `router.upstream.probes{result}`.

## Speed

Every streamed reply is timed as it passes through the router:

- **Time to first token** (`ttft_ms`): from sending the request upstream to
  the first token the client sees, text or tool call. It covers everything
  before generation: connecting, the upstream's queue, loading the model,
  reading the prompt. A reasoning model's hidden thinking counts too, when
  the upstream doesn't stream it.
- **Tokens per second** (`tokens_per_sec`): output tokens after the first,
  over the time from the first token to the last. It needs at least 100 ms
  between the first and last token, and the upstream's output token count in
  the stream. Anthropic, Ollama and Gemini streams carry it. On an
  OpenAI-format stream the router reads it only from the chunk that ends the
  reply: vulcan puts it there, but OpenAI's own API sends it in a later chunk,
  and only when asked, so its streams get a time to first token and no
  tokens per second.

Non-streamed requests aren't timed: their reply arrives in one piece, so the
router can't see when generation started. For a stream, `latency_ewma_ms` is
the time until the upstream answered with headers, which can be long before
the first token.

Each request's speed is in the request log and dashboard feed (`ttft_ms`,
`tokens_per_sec`, and `opensourcellmrouter watch` prints them), each
upstream's running average is in `/health/upstreams`, and the distributions are the
`router.response.ttft_ms` and `router.response.tokens_per_sec` histograms.
Routing doesn't use them yet; the `throughput` rule still reads the configured
`throughput_tokens_per_sec`.

## Rate limits

Each provider has a rate limiter. It routes around the provider once a
budget is spent, before the provider starts answering 429.

```toml
[[providers]]
name = "openrouter"
# ...
rate_limit = { requests_per_minute = 20, requests_per_day = 50 }

[[providers]]
name = "cloudflare"
# ...
rate_limit = { requests_per_minute = 20, units_per_day = 10000, units_header = "cf-ai-neurons" }
```

| Field | Meaning |
|---|---|
| `requests_per_minute`, `requests_per_day` | rolling minute; UTC day |
| `tokens_per_minute`, `tokens_per_day` | input + output tokens, from each reply's usage |
| `units_per_day`, `units_header` | a daily budget summed from a reply header, e.g. Cloudflare's neurons |
| `per_model` | budgets per model instead of shared by the provider |

Whether or not any of that is set, the router also follows what upstreams
say in their replies:

- A **429** holds off for its `Retry-After` (30 s without one). It holds
  off the whole provider when the reply carries rate-limit headers or a
  configured daily budget is spent; then the account is out, and with a
  spent daily budget the hold lasts until the next UTC day. A *bare* 429
  (no rate-limit headers, no spent budget) holds only that model, since
  aggregators like numes answer 429 when one model's backend is
  overloaded. With `per_model`, every hold is per model. A 503 with
  `Retry-After` is handled the same way.
- **`anthropic-ratelimit-<kind>-{limit,remaining,reset}`**,
  **`x-ratelimit-{limit,remaining,reset}-{requests,tokens}`** (OpenAI) and
  **`x-ratelimit-{limit,remaining,reset}`** (OpenRouter): a kind reported at
  0 remaining holds off until its reset.

A 429 isn't counted against health: the upstream isn't broken, just busy.
The request fails over like any other failure. When every candidate for a
request is held off, the router answers **429 with `Retry-After`** (when the
first one has budget again) instead of 400, so clients back off.

Counts live in memory, so a restart resets the day's tally. Upstream headers
and 429s still catch anything that slips through.

Rate-limit state is in `GET /health/upstreams` under `rate_limits`, on
`/dashboard`, and in the OTel gauges `router.ratelimit.used`,
`router.ratelimit.limit` (by `window`), `router.ratelimit.remaining` (by
`kind`, as reported) and `router.ratelimit.blocked`.
