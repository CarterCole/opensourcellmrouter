# Upstream status (`llm-upstream-status/1`)

An upstream can tell the router what it is doing right now: which requests it
is running, which are waiting, which model is loaded, and the model swaps its
queue will cause. The router discovers this on its own, polls it, passes the
documents to the dashboard unchanged, and exports what's in them as OTel
gauges. Nothing is configured per upstream.

vulcan (`vulcan serve`) implements it. Any server can: it is one GET.

## Discovery

At startup, and every 10 minutes afterwards for origins that did not answer,
the router sends

```
GET <origin>/.well-known/llm-upstream-status
```

to each distinct origin among its `openai` and `ollama` providers. The origin
is the provider's `base_url` with a trailing `/v1` removed, so `local-llama`
(`http://localhost:8080/v1`) and `vulcan` (`http://localhost:8080`) share one
origin and one status. No credentials are sent. (An origin can keep a path:
`https://openrouter.ai/api/v1` is asked at
`https://openrouter.ai/api/.well-known/llm-upstream-status`, and simply 404s.)

An origin supports the spec if it answers 200 with a JSON object whose `spec`
is `llm-upstream-status/1` or `llm-upstream-status/1.<minor>`. Anything else
(404, not JSON, another spec, a body over 1 MiB, no answer within 5 seconds)
means it does not, and it is left alone until the next discovery round.
A supported origin is polled every `[server] upstream_status_secs` (default 2,
`0` turns discovery and polling off). A failed poll keeps the last document
and reports the error beside it; after 3 failed polls in a row the document is
dropped and the origin goes back to discovery. Since it most likely just
restarted, it is asked again after 5 seconds, then 10, 20 and so on up to the
10-minute round.

## The document

```json
{
  "spec": "llm-upstream-status/1",
  "time_ms": 1764770000000,
  "server": {"name": "vulcan", "version": "0.1.0"},
  "queue": {
    "concurrency": 1,
    "running": [
      {"id": "q41", "kind": "chat", "endpoint": "/v1/chat/completions", "model": "llama3.2-3b",
       "state": "running", "queued_ms": 1764769999000, "started_ms": 1764769999400}
    ],
    "waiting": [
      {"id": "q42", "kind": "decision", "endpoint": "/v1/systemone", "model": "gemma-3-it-4b-q4_k_m",
       "state": "waiting", "queued_ms": 1764769999800}
    ]
  },
  "models": {
    "resident": [{"name": "llama3.2-3b", "size_bytes": 2306867200, "vram_bytes": 2306867200, "loaded_ms": 1764700000000}],
    "loading": null,
    "available": [{"name": "gemma-3-it-4b-q4_k_m", "size_bytes": 2489757856}],
    "schedule": [
      {"model": "gemma-3-it-4b-q4_k_m", "for_request": "q42", "requests_before": 1, "load_ms": 5400}
    ]
  },
  "extensions": {}
}
```

Only `spec` and `time_ms` are required; a consumer shows what is there.

| Field | Meaning |
|---|---|
| `spec` | `llm-upstream-status/1`. Additive changes keep the major version |
| `time_ms` | the upstream's clock, Unix milliseconds. All other `*_ms` timestamps are on this clock, so a consumer computes ages against `time_ms`, not its own clock |
| `server` | `name`, `version` |
| `queue.concurrency` | how many requests run at once |
| `queue.running[]`, `queue.waiting[]` | jobs; `waiting` is in the order they will run |
| job `id` | opaque, stable while the job exists |
| job `kind` | `chat`, `completion`, `decision`, `embedding`, or anything else |
| job `endpoint` | the path it came in on |
| job `model` | the model it needs (the name `/v1/models` lists) |
| job `state` | `waiting`, `loading` (its model is being loaded), `running` |
| job `queued_ms`, `started_ms` | when it arrived and when it got its turn |
| `models.resident[]` | loaded models: `name`, `size_bytes`, `vram_bytes`, `loaded_ms` |
| `models.loading` | `{name, since_ms}` while a model loads, else `null` |
| `models.available[]` | models it can load on demand: `name`, `size_bytes` |
| `models.schedule[]` | the model loads the queue will cause, in order: `model`, `for_request` (the job id that triggers it), `requests_before` (jobs ahead of that one), `load_ms` (expected load time, from the last load of that model; absent if never loaded) |
| `extensions` | anything server-specific, keyed by server name. Passed through unread |

Prompts, outputs and client identities never appear in the document: it is
served without authentication.

The endpoint must answer without waiting for running work (vulcan answers from
its queue's own lock, never the model's).

## In the router

`GET /dashboard/upstreams` (behind the same auth as `/dashboard`) returns

```json
{"interval_secs": 2,
 "upstreams": [{"origin": "http://localhost:8080", "providers": ["local-llama", "vulcan"],
                "supported": true, "fetched_ms": 1764770000012, "error": null,
                "status": { "...": "the upstream's document, verbatim" }}]}
```

with every discovered origin, supported or not. `fetched_ms` is the router's
clock; `error` is why the last fetch failed (`HTTP 404`, `couldn't connect`,
`timed out`, ...). With `upstream_status_secs = 0` it returns
`{"interval_secs": 0, "upstreams": []}`.

`/dashboard` polls it every `interval_secs` and shows a card per supported
upstream: its resident and loading models, the running and waiting jobs with
how long each has run or waited (by the upstream's `time_ms`), and the swap
schedule. The models it could load are in the card's tooltip. A card turns
amber while its polls are failing. Origins that don't serve the spec are listed
on one muted line, with their errors in its tooltip. Every string in a document
is shown as text, never as markup.

### Metrics

With `[telemetry]` on, each export reports (see [telemetry.md](telemetry.md)):

| Instrument | Attributes | Value |
|---|---|---|
| `router.upstream.status.supported` | `origin` | 1 while the origin serves the spec, else 0 |
| `router.upstream.queue.running` | `origin`, `server` | `queue.running` length |
| `router.upstream.queue.waiting` | `origin`, `server` | `queue.waiting` length |
| `router.upstream.queue.oldest_wait_ms` | `origin`, `server` | `time_ms` minus the earliest waiting `queued_ms`; 0 when nothing waits |
| `router.upstream.models.scheduled_loads` | `origin`, `server` | `models.schedule` length |
| `router.upstream.models.resident` | `origin`, `server`, `model` | 1 per `models.resident` entry |
| `router.upstream.models.loading` | `origin`, `server`, `model` | 1 while `models.loading` names it |

`server` is the document's `server.name`. A gauge whose field the document
leaves out isn't reported, and none are for an origin without a document.
