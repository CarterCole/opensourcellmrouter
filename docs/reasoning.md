# Reasoning

Reasoning models can think before they answer. The router accepts a reasoning
control on a request and translates it to whichever mechanism the chosen
provider speaks, so one request shape works across providers.

## Requesting it

On an OpenAI-shaped request (`POST /v1/chat/completions`), send an
OpenRouter/numes-style `reasoning` object:

```json
{
  "model": "gemini-3.8-flash",
  "messages": [{"role": "user", "content": "How many r's in strawberry?"}],
  "reasoning": { "effort": "high" }
}
```

| Field | Meaning |
|---|---|
| `effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`. `none` turns reasoning off. |
| `enabled` | `false` turns reasoning off (equivalent to `effort: "none"`); `true` asks for it without choosing a level. |
| `max_tokens` | Reasoning token budget. Accepted but not yet forwarded. |
| `exclude` | Keep reasoning out of the response. Accepted but not yet forwarded. |

Anthropic clients (`POST /v1/messages`) set `output_config.effort` directly,
which populates the same canonical field.

## How it maps

Internally this becomes `ChatRequest.effort` (`src/canonical.rs`). Each provider
translates it:

- **`google`** — `effort` → `generationConfig.thinkingConfig.thinkingBudget`:
  `none`/`minimal` → 0, `low` → 1024, `medium` → 8192, `high` → 24576,
  `xhigh`/`max` → 32768, anything else → −1 (let the model decide).
- **`openai`** — `effort` is re-emitted as a `reasoning: { effort }` object on
  the outbound request, for upstreams that understand it (numes/OpenRouter).
- **`anthropic`** — carried through as `output_config.effort`.

A request that sends no reasoning control leaves the provider on its own default.
