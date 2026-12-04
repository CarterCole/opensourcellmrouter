# Providers

Each `[[providers]]` entry in `config.toml` is an upstream LLM backend.
`src/provider.rs` translates the canonical `ChatRequest`/`ChatResponse`
(`src/canonical.rs`) to and from whichever wire format the provider speaks,
based on its `format`. Every format supports both plain and streaming
(`stream: true`) requests, and inline (base64) images. Audio, which only
OpenAI-format clients can send (`input_audio`), reaches only `openai`
providers; the others drop it and log a warning.

```toml
[[providers]]
name = "openai"
format = "openai"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
cost_per_1m_tokens = 5.0
quality = 80
latency_ms = 600
throughput_tokens_per_sec = 60
```

| Field | Meaning |
|---|---|
| `name` | How `routers` and plugins refer to this provider. |
| `format` | `"openai"`, `"anthropic"`, `"ollama"`, `"google"`, or `"comfy"` — see below. |
| `base_url` | Provider root. Trailing `/` is stripped. |
| `api_key_env` | Env var holding the API key, read lazily at call time. Omit for providers that don't need one (local servers, Ollama). |
| `pricing_file` | Optional JSON of per-model prices (`{"models": {id: {"prompt", "completion"}}}`, USD per 1M tokens), loaded at startup. A listed model is scored with its own prices by `price` and `fallback` rules instead of `cost_per_1m_tokens`. A missing or malformed file stops the router from starting. Once the provider's model list is discovered, any priced model it doesn't report is logged as a warning. A dated snapshot (`claude-opus-4-5-20251101`) uses its alias's price (`claude-opus-4-5`). `scripts/fetch_anthropic_prices.py` and `scripts/fetch_openai_prices.py` write these files from the [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) and [OpenAI](https://developers.openai.com/api/docs/pricing) pricing pages (standard short-context tier); rerun them when prices change. |
| `cost_per_1m_tokens`, `quality`, `latency_ms`, `throughput_tokens_per_sec` | Used by the `price`/`latency`/`throughput`/`fallback` [router rules](routers.md); otherwise informational. |

## `format = "openai"`

Speaks the OpenAI chat completions API: `POST {base_url}/chat/completions`,
bearer-auth via `api_key_env`. Also used for any OpenAI-compatible server
(e.g. `llama-server`, vLLM, or Ollama's `/v1` compatibility endpoint) and for
OpenAI-compatible cloud APIs such as Cloudflare Workers AI or
[xAI](https://docs.x.ai/) (`base_url = "https://api.x.ai/v1"`,
`api_key_env = "XAI_API_KEY"`).

[OpenRouter](https://openrouter.ai/docs/quickstart) works the same way: `format = "openai"`, `base_url = "https://openrouter.ai/api/v1"`, `api_key_env = "OPENROUTER_API_KEY"`. Put the key in `.env` (the `OPENROUTER_API_KEY=` line is already there).

At startup the router lists every model the provider reports (`GET {base_url}/models`). On OpenRouter that is about 480 models, and each one's context length and per-token pricing are kept, so `discover` rules can match any OpenRouter model ID. `price` and `fallback` rules score each candidate with that model's discovered price (blended 3:1 input:output) when it has one, and fall back to the provider's `cost_per_1m_tokens` otherwise.

## `format = "anthropic"`

Speaks the Anthropic Messages API: `POST {base_url}/messages` with an
`anthropic-version` header and `x-api-key` auth from `api_key_env`. Since
`/messages` is appended directly, `base_url` includes the `/v1`:

```toml
[[providers]]
name        = "anthropic"
format      = "anthropic"
base_url    = "https://api.anthropic.com/v1"
api_key_env = "ANTHROPIC_API_KEY"
```

At startup the router lists the models the API reports (`GET {base_url}/models`, paged, active and deprecated models only). That needs `ANTHROPIC_API_KEY` set; without it the provider is skipped as usual. Dated snapshots such as `claude-haiku-4-5-20251001` are listed as returned by the API.

Streaming works too. A `stream: true` request is sent upstream with
`"stream": true`, and the provider's SSE events (`content_block_delta` text
and `input_json_delta` tool-argument deltas, `message_delta` stop reason and
usage) are re-rendered live for whichever endpoint the client called. So
Claude Code on `/v1/messages`, Copilot CLI on `/v1/chat/completions` and
Codex on `/v1/responses` can all stream from a Claude model, tool calls
included. Some things don't carry over:

- Thinking blocks, and server-side tool blocks such as `server_tool_use`, are
  dropped from the stream, as they are from a plain reply — see
  [Thinking blocks](#thinking-blocks).
- An upstream `error` event mid-stream (e.g. `overloaded_error`) cuts off the
  client's connection, so the client sees a failed stream rather than one
  that looks complete.

### Thinking blocks

Current Claude models think adaptively by default and answer with `thinking`
blocks (their text is empty unless the request sets `thinking.display` to
`"summarized"`) or `redacted_thinking` blocks. The router doesn't carry them
through, streamed or not:

- They are dropped from the provider's reply. The thinking still happens and
  is billed, and `thinking` and `output_config.effort` in a request are
  forwarded as usual, but the client gets only the text and tool calls, and
  summarized thinking text is discarded.
- `thinking` and `redacted_thinking` blocks in an incoming `/v1/messages`
  request, such as a client replaying its history, are dropped before the
  request is forwarded. An assistant turn left with nothing in it is omitted.
- Other block types the router doesn't model (`server_tool_use`,
  `web_search_tool_result`, `document`, anything Anthropic adds later) are
  dropped the same way instead of failing the request. Unlike thinking,
  content in an incoming request is something the model won't see, so that
  is logged as a warning.

The API wants thinking blocks passed back unchanged, but accepts a history
with none, so dropping every one is safe. The cost is that the model answers
each turn without its earlier reasoning, between the tool calls of a single
task included.

## `format = "ollama"`

Speaks [Ollama](https://ollama.com)'s native API directly — `POST
{base_url}/api/chat` — rather than its OpenAI-compatible mode. `base_url` is
Ollama's root with **no** `/v1` suffix, e.g. `http://localhost:11434`.
`api_key_env` is normally omitted (Ollama doesn't require auth by default).

```toml
[[providers]]
name = "ollama"
format = "ollama"
base_url = "http://localhost:11434"
```

## `format = "google"`

Google's Gemini **native** API — not the OpenAI-compatibility shim. One provider backs chat, images, embeddings and audio, because Gemini models everything through `generateContent`:

```toml
[[providers]]
name        = "gemini"
format      = "google"
base_url    = "https://generativelanguage.googleapis.com/v1beta"   # no /openai suffix
api_key_env = "GEMINI_API_KEY"
pricing_file = "gemini-prices.json"
```

Auth is the `x-goog-api-key` header (not `Authorization: Bearer`). The adapter (`src/formats/google.rs`) translates:

- **Chat / streaming** — `:generateContent` and `:streamGenerateContent?alt=sse`, including tool calling (Gemini `functionCall`/`functionResponse`, matched by function name since Gemini calls carry no id) and structured outputs (`responseJsonSchema`).
- **Reasoning** — the canonical `effort` level (set by Anthropic clients, or by a `reasoning` object on an OpenAI request — see [reasoning.md](reasoning.md)) maps to `thinkingConfig.thinkingBudget`: `none`→0, `low`/`medium`/`high`/`xhigh`/`max`→increasing budgets.
- **Images** (`POST /v1/images`) — image models (`gemini-3-pro-image`, `nano-banana-pro-preview`, …) render via `generateContent` with `responseModalities:["IMAGE"]`; the inline-data result is returned in the OpenAI/numes `data[].b64_json` shape.
- **Embeddings** (`POST /v1/embeddings`) — text input is embedded with `:batchEmbedContents`; `dimensions` maps to `outputDimensionality`.
- **Audio** — `POST /v1/audio/speech` (TTS) sends `responseModalities:["AUDIO"]` with a prebuilt `voice` and returns the audio bytes; `POST /v1/audio/transcriptions` sends the uploaded clip to `generateContent` and returns `{text}`.

Model ids drift: `gemini-2.5-flash-lite` and `gemini-2.5-flash` are retired for new keys (use `gemini-3.5-flash-lite`, `gemini-3.8-flash`). Image generation needs billing enabled — the free tier's image quota is 0.

## `format = "comfy"`

A local or remote **ComfyUI** server, for image generation only (`POST /v1/images`). Chat/embeddings are unsupported. The provider builds a default txt2img graph from `[providers.comfy]`, submits it to `POST /prompt`, polls `GET /history/{id}`, and fetches each rendered image from `GET /view`:

```toml
[[providers]]
name     = "comfy"
format   = "comfy"
base_url = "http://100.116.142.112:8188"     # ComfyUI root (LAN/tailnet)
  [providers.comfy]
  models     = ["sdxl"]                       # what clients pass as "model"
  checkpoint = "sd_xl_base_1.0.safetensors"   # exact ComfyUI filename
  steps      = 25
  cfg        = 7.0
  sampler    = "dpmpp_2m"
  scheduler  = "karras"
  width      = 1024
  height     = 1024
  negative_prompt = "blurry, low quality"
  timeout_secs    = 180
```

Each id in `models` routes `/v1/images` to this provider and renders with the same checkpoint. See `src/formats/comfy.rs` for the graph shape.

### Model discovery

At startup, `ModelRouter::discover_models` asks every provider which models it has. The source depends on the format:

| `format` | Request | Needs a key |
|---|---|---|
| `ollama` | `GET {base_url}/api/tags` (models Ollama has pulled), then `POST /api/show` per model (capabilities, family, trained context window) | no |
| `openai` | `GET {base_url}/models` (OpenRouter also returns context length and pricing) | yes for OpenAI, no for OpenRouter |
| `anthropic` | `GET {base_url}/models`, paged with `limit`/`after_id` | yes |
| `google` | `GET {base_url}/models`, paged with `pageToken` (context length; image models flagged `image` output) | yes |
| `comfy` | none — the configured `[providers.comfy] models` are the model list | no |

The results are logged and cached for the [`discover` router rule](routers.md#discover), which routes a request straight to a provider if its `model` is one that provider reports. This keeps routing in sync with what is actually available, without maintaining `routers` by hand. For Ollama that means the models you `ollama pull`/`rm`; for OpenRouter, every model it lists.

If a provider's listing fails (not running, bad key, network), discovery logs a warning and that provider has no known models. `discover` rules for it pass through to the next rule, same as if it had never matched.

### Checking `pricing_file` against discovery

After discovery, the router compares each provider's `pricing_file` with the models that provider reported. Any priced model it doesn't report is logged as a warning, like this:

```
WARN pricing_file for provider 'anthropic' prices model 'claude-mythos-5', which the provider doesn't report; check the ID or rerun the price scraper
```

Common causes:

- **Retired models.** `scripts/fetch_anthropic_prices.py` skips rows the pricing page marks "retired", so they don't appear in the file. A model the page doesn't mark, but the API no longer lists, still warns (Sonnet 4.5 at the moment). Its price only applies to a request that names it.
- **Limited-access models.** Some models, such as Mythos, only appear for accounts that have access.
- **Naming differences.** The pricing page names aliases (`claude-haiku-4-5`), while the API may list a dated snapshot (`claude-haiku-4-5-20251001`). The check and the price lookup both treat a trailing `-YYYYMMDD` as the alias, so this case is not reported.

Providers without a `pricing_file`, and OpenRouter (whose prices come from discovery itself), get no check.
