# Coding agents

Point a coding agent at the router instead of straight at a provider, so
its requests flow through the router's classifiers, plugins, failover,
budgets and dashboard like everything else. Any tool that lets you set a
custom base URL for an OpenAI- or Anthropic-compatible API works. The router
serves three chat wire formats:

| Endpoint | Wire format | Used by |
|---|---|---|
| `/v1/messages` | Anthropic Messages | Claude Code, Zed's Anthropic-compatible provider |
| `/v1/chat/completions` | OpenAI Chat Completions | Copilot CLI, Aider, opencode, Continue, Cline / Roo Code / Kilo Code, Zed, Cursor |
| `/v1/responses` | OpenAI Responses | Codex CLI / Codex App |

Each tool's requests are converted to the router's canonical request, routed
by your `routers` chain, and sent to whatever provider wins, in that
provider's own format. So Claude Code can run on an Ollama model and Codex
can run on Claude: the client format and the upstream format are
independent.

## 1. Run the router

```bash
export ROUTER_API_KEY=$(openssl rand -hex 24)   # config.ollama.toml requires it
cargo run -- config.ollama.toml
```

This binds `http://localhost:8090`, with the dashboard at
`http://localhost:8090/dashboard`. Check the dashboard first whenever a tool
misbehaves: it shows every request live, with its tags, the provider and
model that answered, and any error.

## 2. Give each agent a key

Every snippet below has an "API key" slot. Put a router key there:

- **Router with `api_key_env` or `[server.api_keys]`** (`config.ollama.toml`
  sets `api_key_env = "ROUTER_API_KEY"`; any router with `host = "0.0.0.0"`
  must have one): use that key's value. The router accepts it as
  `Authorization: Bearer <key>`, `x-api-key: <key>` or `?api_key=<key>`, so
  every tool below can send it without extra headers.
- **Router with no inbound auth** (no `api_key_env`, `[server.api_keys]` or
  `[server.kith]`, which the router only allows on a loopback `host` unless
  `allow_unauthenticated = true`): the value is ignored,
  but most tools refuse to start without one, so use any placeholder such as
  `dummy`.

A key per agent is worth the extra lines. `[server.api_keys]` names each key,
the request log and dashboard record that name as `client`, and each key can
carry its own limits (see [`security.md`](security.md#limits-per-key)):

```toml
[server.api_keys]
claude-code = { env = "ROUTER_KEY_CLAUDE_CODE", requests_per_min = 120, daily_budget_usd = 20.0 }
codex       = { env = "ROUTER_KEY_CODEX", daily_budget_usd = 10.0 }
aider       = { env = "ROUTER_KEY_AIDER", providers = ["ollama"] }   # local models only
```

A key with `providers`, `models` or a budget can reach only the chat
endpoints and `/v1/models`, which is all a coding agent needs.

## 3. Make sure the model name resolves

Every agent sends a model name, and your `routers` chain has to turn it into
a provider. `GET /v1/models` lists the models the router knows about
(discovered Ollama models, `rewrite_model` targets, `random` candidates):

```bash
curl -s -H "Authorization: Bearer $ROUTER_API_KEY" http://localhost:8090/v1/models | jq -r '.data[].id'
```

Either configure the agent with one of those names, or add a rule that
catches the names the agent sends by default. Claude Code, for example, asks
for `claude-*` models, so to serve it from a local model:

```toml
[[routers]]
type          = "prefix"
model_prefix  = "claude-"
provider      = "ollama"
rewrite_model = "qwen3-coder:30b"
```

Put it before the rules that would otherwise claim those names (with an
`anthropic` provider configured, a plain `prefix` rule for `claude-` without
`rewrite_model` sends them to Claude unchanged). A `fallback` rule last means
every name resolves to *something*; check the `X-Router-Provider` and
`X-Router-Model` response headers, or the dashboard, to see what.

Coding agents lean hard on streaming and tool calling. Whatever model the
router picks has to support tools, or the agent will chat but never edit a
file. Try a tool-using prompt ("list the files in this directory") before
real work.

## Quick start: `launch-coding-agent.sh`

`./launch-coding-agent.sh <claude|copilot|codex> [host:port] [-- extra args]`
sets the env vars and config overrides for the three CLIs below and execs
the tool. `host:port` defaults to `localhost:8090`; it sends
`$ROUTER_API_KEY` as the key when that's set, and `dummy` otherwise:

```bash
./launch-coding-agent.sh claude                      # -> localhost:8090
./launch-coding-agent.sh claude 192.168.1.50:8090    # -> a remote router
COPILOT_MODEL=llama3.1:8b ./launch-coding-agent.sh copilot
./launch-coding-agent.sh codex -- --some-codex-flag
```

`COPILOT_MODEL` must already be set (the script doesn't pick a default),
since it has to be a model your router config resolves. The sections below
explain what the script sets, for setting a tool up by hand.

Traffic to the router is plain HTTP. Across a network you don't trust, put
TLS in front of it (see [`security.md`](security.md)).

---

## Claude Code

Speaks Anthropic Messages (`/v1/messages`) and always streams. Point
`ANTHROPIC_BASE_URL` at the router root, without `/v1`:

```bash
export ANTHROPIC_BASE_URL=http://localhost:8090
export ANTHROPIC_AUTH_TOKEN="$ROUTER_API_KEY"      # sent as Authorization: Bearer
claude
```

Claude Code asks for Anthropic model IDs (`claude-sonnet-…`, `claude-haiku-…`)
by default, so either route those (see step 3) or name router models
directly:

```bash
export ANTHROPIC_MODEL=qwen3-coder:30b                 # the main model
export ANTHROPIC_DEFAULT_HAIKU_MODEL=llama3.1:8b       # background tasks (titles, summaries)
```

`ANTHROPIC_DEFAULT_SONNET_MODEL` and `ANTHROPIC_DEFAULT_OPUS_MODEL` likewise
pin what the `sonnet` and `opus` aliases in `/model` mean. The same variables
can go in the `env` block of `~/.claude/settings.json` instead of your shell.

Things to know:

- **Model picker.** At startup Claude Code fetches `/v1/models` and adds to
  `/model` the IDs that contain `claude` or `anthropic`. Models behind a
  `prefix` rule without `rewrite_model` aren't listed there, so the picker
  only shows them when you set them with the variables above.
- **Token counts.** The router doesn't serve
  `/v1/messages/count_tokens`. Claude Code falls back to an estimate, so
  `/context` shows approximate numbers. Nothing else is affected.
- **Beta features.** The router re-encodes every request for its upstream
  rather than forwarding it byte-for-byte, so most `anthropic-beta`
  features Claude Code asks for (context management, tool search, strict
  tool schemas) are dropped on the way, harmlessly. If an upstream rejects a
  request over one of them anyway, set
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`.

See Anthropic's [LLM gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol)
for the full list of what Claude Code sends a gateway.

## Codex CLI / Codex App

Codex speaks only the OpenAI Responses API (`/v1/responses`). Add a custom
`model_provider` to `~/.codex/config.toml`:

```toml
model_provider = "local-router"
model          = "qwen3-coder:30b"   # a model your router resolves

[model_providers.local-router]
name     = "local-router"
base_url = "http://localhost:8090/v1"
wire_api = "responses"
env_key  = "LOCAL_ROUTER_KEY"
```

```bash
export LOCAL_ROUTER_KEY="$ROUTER_API_KEY"   # any non-empty value on a router without auth
codex
```

Codex won't start unless the variable named by `env_key` is set.

## GitHub Copilot CLI

Speaks OpenAI Chat Completions and needs streaming and tool calling:

```bash
export COPILOT_PROVIDER_BASE_URL=http://localhost:8090/v1
export COPILOT_PROVIDER_TYPE=openai
export COPILOT_PROVIDER_API_KEY="$ROUTER_API_KEY"
export COPILOT_MODEL=llama3.1:8b      # a model your router resolves
copilot
```

## Aider

Aider uses OpenAI Chat Completions through LiteLLM. Prefix the model name
with `openai/` so it goes to your base URL; Aider strips the prefix before
sending:

```bash
export OPENAI_API_BASE=http://localhost:8090/v1
export OPENAI_API_KEY="$ROUTER_API_KEY"
aider --model openai/qwen3-coder:30b
```

Aider warns that it doesn't know the model's context window or price; that's
expected for a custom endpoint. Add `--weak-model openai/<smaller model>` to
send commit messages and summaries to something cheaper.
([Aider docs](https://aider.chat/docs/llms/openai-compat.html))

## opencode

Add the router as a provider in `opencode.json` (project root) or
`~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "router": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LLM Router",
      "options": {
        "baseURL": "http://localhost:8090/v1",
        "apiKey": "{env:ROUTER_API_KEY}"
      },
      "models": {
        "qwen3-coder:30b": { "name": "Qwen3 Coder 30B" },
        "auto": { "name": "Router picks" }
      }
    }
  }
}
```

Then pick `router/qwen3-coder:30b` with `/models`. Each key under `models`
is sent as-is, so `auto` works when a `fallback`, `cev` or `llm` rule
resolves arbitrary names. ([opencode docs](https://opencode.ai/docs/en/providers/))

## Continue (VS Code, JetBrains)

In `~/.continue/config.yaml`:

```yaml
name: Router
version: 0.0.1
schema: v1
models:
  - name: Router (Qwen3 Coder)
    provider: openai
    model: qwen3-coder:30b
    apiBase: http://localhost:8090/v1
    apiKey: ${{ secrets.ROUTER_API_KEY }}   # or the key itself
    roles: [chat, edit, apply]
```

For a model named like an OpenAI reasoning model (`gpt-5*`, `o*`), Continue
switches to `/responses` on its own; the router serves that too, but
`useResponsesApi: false` keeps it on Chat Completions.
([Continue docs](https://docs.continue.dev/customize/model-providers/top-level/openai))

## Cline, Roo Code, Kilo Code

All three have an **OpenAI Compatible** provider in their settings panel:

| Field | Value |
|---|---|
| API Provider | OpenAI Compatible |
| Base URL | `http://localhost:8090/v1` |
| API Key | your router key |
| Model ID | a model your router resolves, e.g. `qwen3-coder:30b` |

Under model configuration, set the context window to the model's real one
and turn on image support only if the model has it; these extensions can't
read either from the router.
([Cline docs](https://docs.cline.bot/provider-config/openai-compatible))

## Zed

In Zed's `settings.json`:

```json
{
  "language_models": {
    "openai_compatible": {
      "llm-router": {
        "api_url": "http://localhost:8090/v1",
        "available_models": [
          { "name": "qwen3-coder:30b", "display_name": "Qwen3 Coder (router)", "max_tokens": 32768 }
        ]
      }
    }
  }
}
```

Enter the key in the Agent panel's provider settings, or set
`LLM_ROUTER_API_KEY` (the provider ID in upper snake case plus `_API_KEY`)
before launching Zed. Zed keeps keys out of `settings.json`.
([Zed docs](https://zed.dev/docs/ai/use-api-access))

## VS Code (Copilot Chat model picker)

The extension in [`vscode-extension/`](../vscode-extension/README.md) adds
the router's models to VS Code's chat model picker.

## Cursor

Cursor has an **Override OpenAI Base URL** setting, but Cursor sends those
requests from its own servers, not from your machine, so
`http://localhost:8090/v1` never reaches the router. It only works with a
router reachable from the internet over HTTPS (for example behind a
Cloudflare Tunnel, with `[server.api_keys]` set), and even then only Chat
and Agent use it: Tab completion stays on Cursor's models. A tool from the
list above is a better fit for a local router.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `401` on every request | The router has a key and the tool sent a different one, or none. Check the tool's key variable against `ROUTER_API_KEY` / `[server.api_keys]` |
| `403` | A limited key asked for a model or provider outside its `models` / `providers`, or hit a path other than the chat endpoints and `/v1/models` |
| `402` / `429` with `Retry-After` | A key's `budget_usd` / `daily_budget_usd` / `requests_per_min` ran out, or the upstream provider's rate limit did |
| Router refuses to start | `api_key_env` (or a `[server.api_keys]` entry) names a variable that's unset or empty |
| Replies come from the wrong model | Your `routers` chain matched the name differently than you expected. The dashboard and the `X-Router-Provider` / `X-Router-Model` headers show what answered |
| The agent chats but never edits files | The routed model doesn't support tool calling |
| `/v1/messages/count_tokens` 404s in the log | Expected: Claude Code falls back to estimating |
