# Compliance gate

Decides which callers may use the router, and writes one line per decision.
Design and the endpoint side are in
[llmtracker's `docs/ai-usage-compliance.md`](../../llmtracker/docs/ai-usage-compliance.md).

## Off by default

Without a `[compliance]` section the gate is off. Nothing is checked, and no
file is written. Existing configs behave as they did before the gate existed.

## Configure

```toml
[server]
api_key_env = "ROUTER_API_KEY"        # or [server.api_keys] / [server.kith]

[server.api_keys]
laptop = "ROUTER_KEY_LAPTOP"

[compliance]
mode            = "report"            # or "enforce"
allowed_clients = ["laptop"]          # names from [server.api_keys], or kith subject DIDs
log             = "compliance.jsonl"  # relative to this config file; "" writes no file
```

`log` is resolved against the directory of the config file, not the working
directory, so a service started from `/` still writes next to its config. The
file is opened at startup. If it can't be opened, the router won't start.
A new file is readable by its owner only (`0600`).

## Modes

- **`report`**. Nothing is refused. Each request is logged as `allowed`, or as
  `would_block` when `enforce` would refuse it. Use this first to see who would
  be refused.
- **`enforce`**. Callers not in `allowed_clients` get `403` with a message that
  does not list who is allowed. Unauthenticated requests are refused too.

Startup checks:

- `enforce` needs authentication configured.
- `enforce` needs at least one entry in `allowed_clients`.
- Every name in `allowed_clients` must be a `[server.api_keys]` name or a kith
  subject. A misspelling is refused at startup, because it would lock that
  person out. In `report` mode it is only a warning. If `[server.kith]` accepts
  any subject (`subjects = ["*"]`), kith names can't be checked, and the router
  says so.

## Where the gate runs

In the authorization middleware, for every protected route, streamed requests
included. It is not a plugin: plugins are skipped for streamed requests, and
coding agents stream.

Requests that fail authentication (a missing or wrong key) get `401` before the
gate runs, so they are not in the compliance log.

## Log format

One JSON object per line, `llmrouter.compliance/v1`:

```json
{"schema":"llmrouter.compliance/v1","ts_ms":1732521600000,"client":"laptop","path":"/v1/messages","mode":"enforce","decision":"allowed","reason":null}
{"schema":"llmrouter.compliance/v1","ts_ms":1732521601000,"client":"personal","path":"/v1/messages","mode":"enforce","decision":"blocked","reason":"not_allowed"}
```

- `decision`: `allowed`, `would_block` (report mode), or `blocked` (enforce mode).
- `reason`: `unauthenticated` or `not_allowed`, or `null` when allowed.
- `path` is the request path only. Query strings are not logged, so a
  `?api_key=` credential never reaches the file.

The log holds no prompts, responses or tokens. Token counts and models are in
the request log, which already records `client` on every request. To count
requests per caller, including refused ones:

```bash
jq -r 'select(.client) | .client' compliance.jsonl | sort | uniq -c
```

## Limits

- The gate sees only requests that reach this router. Anything sent directly
  to a provider is outside it.
- The gate knows which key or kith subject was issued to whom. Whether that
  person is an employee depends on how keys are issued.
- Requests refused by the gate are not in the request log, only in
  `compliance.jsonl`.
- A write that fails after startup (for example, a full disk) is logged as a
  warning, and that line is lost. The request itself is not affected.
- The log grows without bound. There is no rotation yet.
