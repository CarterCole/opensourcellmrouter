# LLM Router for VS Code

Adds your self-hosted router's models to VS Code's chat model picker (Language Model Chat Provider API, VS Code 1.104+). Requests go to the router's OpenAI-compatible `/v1/chat/completions` with streaming, tool calling and image input.

## Setup

1. On the router host, listen on the tailnet: `host = "0.0.0.0"` (or the `100.x` address) in `[server]`, and set `api_key_env` or `[server.api_keys]`.
2. Build and install:
   ```bash
   npm install && npm run compile && npx vsce package --no-dependencies
   code --install-extension llm-router-vscode-0.1.0.vsix
   ```
3. Run **LLM Router: Set API Key**, and set `llmRouter.baseUrl` (default `http://gputy:8090`, a Tailscale MagicDNS name).
4. In chat, open the model picker → **Manage Models…** → **LLM Router**.

The router has no model-list endpoint, so models come from the `llmRouter.models` setting. The `id` is sent as `model`, and the router's rules choose the real upstream; `auto` is a good default if a `fallback`/`cev` rule is configured.

**LLM Router: Check Connection** hits `/health`.
