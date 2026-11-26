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
