# Decisions API

`POST /v1/decisions` forwards to Google's Gemini **Decisions API**
(`gemini-decision-1`). It is a structured classifier, not a model router: you
give it shared `input` plus a set of typed `questions`, and it returns
**calibrated probabilities** (output tokens are always 0). It runs each question
independently against the same input, so your own code branches on the results.

It is wired separately from the `providers`/`routers` pipeline because it is not
OpenAI-compatible — a different base path (`/v1beta/decisions`) and auth
(`x-goog-api-key`) than a chat provider.

## Enabling it

```toml
[decisions]
enabled     = true
base_url    = "https://generativelanguage.googleapis.com/v1beta"
api_key_env = "GEMINI_API_KEY"
```

The client never supplies the Google key — it is read from `api_key_env` at
startup and injected server-side. When `enabled = false` (the default),
`POST /v1/decisions` returns 404.

## Request / response

The body is forwarded verbatim and the reply is passed straight back, so the
shape is exactly Google's. Question types are `noul` (yes/no), `choice`, and
`score`.

```bash
curl -X POST http://localhost:8090/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemini-decision-1",
    "input": "The mug I ordered arrived cracked.",
    "questions": {
      "is_damaged": { "type": "noul", "instructions": "Did the item arrive damaged?" },
      "department": {
        "type": "choice",
        "instructions": "Route to the right team",
        "criteria": { "billing": "payments", "shipping": "delivery", "quality": "defects" }
      }
    }
  }'
```

```json
{
  "answers": {
    "is_damaged": { "type": "noul", "noul": 0.99, "confidence": 0.99 },
    "department": {
      "type": "choice", "choice": "quality", "confidence": 0.98,
      "probabilities": { "billing": 0.01, "shipping": 0.01, "quality": 0.98 }
    }
  },
  "usage": { "total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100 }
}
```

Full field reference: <https://aistudio.google.com/docs/decisions-api>.

## Local decision models (`/v1/systemone`)

`POST /v1/systemone` sends a decision to an `ollama`-format provider that
advertises one, such as vulcan-llm.
It uses the Jev / System One wire format: `noul`, `choice` and `score` questions
over a `state` (Gemini's field is `input`). The model never generates text, and
each answer is a probability.

There's nothing to configure. At startup the router lists each `ollama`
provider's models (`GET /api/tags`) and asks about each one
(`POST /api/show`). A model whose `capabilities` include `"decision"` can be
asked:

```json
{"capabilities": ["completion", "decision"]}
```

The request's optional `model` picks the model:

- **With a `model`**: the first provider (by name) that reported `"decision"`
  for that model answers. A plain Ollama serving the same model name is
  skipped, because it has no `/v1/systemone`. If no provider reported it, the
  router answers `404`.
- **Without a `model`**: the first provider that reported `"decision"` for any
  model answers with the model it has loaded.

The body and reply pass through unchanged, so a Jev client pointed at the
router works as it would against the provider. Extras such as `task`,
`namespace`, `debias` and the reply's `x_cev.decision_id` arrive unchanged too.

```bash
curl -X POST http://localhost:8090/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:8b",
    "state": {"ticket": "The app crashes when I tap Log in"},
    "questions": {
      "team": {"type": "choice", "instructions": "Which team?",
               "criteria": {"billing": "Payments", "tech": "Bugs and crashes"}},
      "refund": {"type": "noul", "instructions": "Is a refund requested?"}
    }
  }'
```

`GET /v1/models` lists `"decision"` in each such model's `capabilities`, so a
client can find out which models can decide before it asks.

Limits:

- Discovery runs once, at startup. A provider that gains the endpoint later is
  found on the next restart.
- Only `/v1/systemone` is forwarded. The provider's `/v1/feedback`,
  `/v1/examples` and decision log (`GET /v1/decisions`, `/v1/tasks`,
  `/v1/stats`, `/v1/export`) are not reached through the router. On the
  router, `POST /v1/feedback` corrects the `cev` classifier, and
  `POST /v1/decisions` is Gemini's.
- A key with limits (`providers`, `models`, `budget_usd` or `daily_budget_usd`)
  can't use it, as with the other passthrough endpoints. The compliance gate,
  when configured, applies as it does to every route.
