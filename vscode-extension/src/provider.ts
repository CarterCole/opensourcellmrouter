import * as vscode from "vscode";

export const VENDOR = "llm-router";
export const SECRET_KEY = "llmRouter.apiKey";

interface ModelSetting {
  id: string;
  name?: string;
  maxInputTokens?: number;
  maxOutputTokens?: number;
  toolCalling?: boolean;
  imageInput?: boolean;
}

type OpenAiContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

interface OpenAiMessage {
  role: "system" | "user" | "assistant" | "tool";
  content?: string | OpenAiContentPart[] | null;
  tool_calls?: { id: string; type: "function"; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
}

/** A pasted key often carries whitespace, quotes, or the "Bearer " / "Authorization:" prefix; the router compares the key exactly. */
export function cleanKey(raw: string): string {
  return raw
    .trim()
    .replace(/^authorization:\s*/i, "")
    .replace(/^bearer\s+/i, "")
    .replace(/^["']|["']$/g, "")
    .trim();
}

export function routerUrl(path: string): string {
  const base = vscode.workspace.getConfiguration("llmRouter").get<string>("baseUrl", "http://gputy:8090");
  return base.replace(/\/+$/, "").replace(/\/v1$/, "") + path;
}

export class RouterChatProvider implements vscode.LanguageModelChatProvider {
  private readonly changed = new vscode.EventEmitter<void>();
  readonly onDidChangeLanguageModelChatInformation = this.changed.event;

  constructor(private readonly secrets: vscode.SecretStorage) {}

  refresh(): void {
    this.changed.fire();
  }

  provideLanguageModelChatInformation(): vscode.LanguageModelChatInformation[] {
    const models = vscode.workspace.getConfiguration("llmRouter").get<ModelSetting[]>("models", []);
    return models
      .filter((m) => m && typeof m.id === "string" && m.id.length > 0)
      .map((m) => ({
        id: m.id,
        name: m.name ?? m.id,
        family: "llm-router",
        version: "1.0.0",
        detail: "via LLM Router",
        tooltip: `Sent to ${routerUrl("/v1/chat/completions")} as model "${m.id}"`,
        maxInputTokens: m.maxInputTokens ?? 128000,
        maxOutputTokens: m.maxOutputTokens ?? 8192,
        capabilities: { toolCalling: m.toolCalling ?? true, imageInput: m.imageInput ?? false },
      }));
  }

  async provideLanguageModelChatResponse(
    model: vscode.LanguageModelChatInformation,
    messages: readonly vscode.LanguageModelChatRequestMessage[],
    options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken,
  ): Promise<void> {
    const timeout = vscode.workspace.getConfiguration("llmRouter").get<number>("requestTimeoutMs", 300000);
    const abort = new AbortController();
    const cancel = token.onCancellationRequested(() => abort.abort());
    const timer = setTimeout(() => abort.abort(new Error(`LLM Router timed out after ${timeout} ms`)), timeout);

    try {
      const body: Record<string, unknown> = {
        model: model.id,
        messages: toOpenAiMessages(messages),
        stream: true,
        max_tokens: model.maxOutputTokens,
      };
      const tools = options.tools ?? [];
      if (tools.length > 0) {
        body.tools = tools.map((t) => ({
          type: "function",
          function: { name: t.name, description: t.description, parameters: t.inputSchema ?? { type: "object", properties: {} } },
        }));
        body.tool_choice = options.toolMode === vscode.LanguageModelChatToolMode.Required ? "required" : "auto";
      }

      const headers: Record<string, string> = { "content-type": "application/json", accept: "text/event-stream" };
      const key = cleanKey((await this.secrets.get(SECRET_KEY)) ?? "");
      if (key) headers.authorization = `Bearer ${key}`;

      const res = await fetch(routerUrl("/v1/chat/completions"), {
        method: "POST",
        headers,
        body: JSON.stringify(body),
        signal: abort.signal,
      });
      if (!res.ok || !res.body) {
        const detail = (await res.text().catch(() => "")).slice(0, 500);
        if (res.status === 401 || res.status === 403) {
          throw new Error(`LLM Router rejected the API key (${res.status}). Run "LLM Router: Set API Key". ${detail}`);
        }
        throw new Error(`LLM Router returned ${res.status}: ${detail}`);
      }
      await readStream(res.body, progress);
    } catch (err) {
      if (token.isCancellationRequested) return;
      throw err instanceof Error ? err : new Error(String(err));
    } finally {
      clearTimeout(timer);
      cancel.dispose();
    }
  }

  // The router has no tokenizer endpoint; ~4 characters per token is close enough for VS Code's budgeting.
  async provideTokenCount(
    _model: vscode.LanguageModelChatInformation,
    text: string | vscode.LanguageModelChatRequestMessage,
  ): Promise<number> {
    const flat =
      typeof text === "string"
        ? text
        : text.content.map((p) => (p instanceof vscode.LanguageModelTextPart ? p.value : "")).join("");
    return Math.ceil(flat.length / 4);
  }
}

function toOpenAiMessages(messages: readonly vscode.LanguageModelChatRequestMessage[]): OpenAiMessage[] {
  const out: OpenAiMessage[] = [];
  for (const msg of messages) {
    const parts: OpenAiContentPart[] = [];
    const toolCalls: NonNullable<OpenAiMessage["tool_calls"]> = [];
    const toolResults: OpenAiMessage[] = [];

    for (const part of msg.content) {
      if (part instanceof vscode.LanguageModelTextPart) {
        parts.push({ type: "text", text: part.value });
      } else if (part instanceof vscode.LanguageModelDataPart) {
        if (part.mimeType.startsWith("image/")) {
          const b64 = Buffer.from(part.data).toString("base64");
          parts.push({ type: "image_url", image_url: { url: `data:${part.mimeType};base64,${b64}` } });
        }
      } else if (part instanceof vscode.LanguageModelToolCallPart) {
        toolCalls.push({ id: part.callId, type: "function", function: { name: part.name, arguments: JSON.stringify(part.input ?? {}) } });
      } else if (part instanceof vscode.LanguageModelToolResultPart) {
        const text = part.content
          .map((c) => (c instanceof vscode.LanguageModelTextPart ? c.value : ""))
          .join("");
        toolResults.push({ role: "tool", tool_call_id: part.callId, content: text });
      }
    }

    // Tool results must directly follow the assistant message that made the calls.
    out.push(...toolResults);

    if (msg.role === vscode.LanguageModelChatMessageRole.Assistant) {
      if (parts.length > 0 || toolCalls.length > 0) {
        out.push({
          role: "assistant",
          content: parts.length > 0 ? parts.map((p) => (p.type === "text" ? p.text : "")).join("") : null,
          ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
        });
      }
    } else if (parts.length > 0) {
      const onlyText = parts.every((p) => p.type === "text");
      out.push({
        role: "user",
        content: onlyText ? parts.map((p) => (p.type === "text" ? p.text : "")).join("") : parts,
      });
    }
  }
  return out;
}

async function readStream(
  body: ReadableStream<Uint8Array>,
  progress: vscode.Progress<vscode.LanguageModelResponsePart>,
): Promise<void> {
  const decoder = new TextDecoder();
  const reader = body.getReader();
  const pending = new Map<number, { id: string; name: string; args: string }>();
  let buffer = "";

  const flushToolCalls = () => {
    for (const call of pending.values()) {
      if (!call.name) continue;
      let input: object = {};
      try {
        input = call.args ? JSON.parse(call.args) : {};
      } catch {
        input = {};
      }
      progress.report(new vscode.LanguageModelToolCallPart(call.id || `call_${Math.random().toString(36).slice(2)}`, call.name, input));
    }
    pending.clear();
  };

  const handle = (data: string): boolean => {
    if (data === "[DONE]") return true;
    let json: any;
    try {
      json = JSON.parse(data);
    } catch {
      return false;
    }
    if (json.error) throw new Error(json.error.message ?? JSON.stringify(json.error));
    const choice = json.choices?.[0];
    const delta = choice?.delta;
    if (delta?.content) progress.report(new vscode.LanguageModelTextPart(delta.content));
    for (const tc of delta?.tool_calls ?? []) {
      const slot = pending.get(tc.index ?? 0) ?? { id: "", name: "", args: "" };
      if (tc.id) slot.id = tc.id;
      if (tc.function?.name) slot.name += tc.function.name;
      if (tc.function?.arguments) slot.args += tc.function.arguments;
      pending.set(tc.index ?? 0, slot);
    }
    if (choice?.finish_reason) flushToolCalls();
    return false;
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).trimEnd();
      buffer = buffer.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      if (handle(line.slice(5).trim())) {
        flushToolCalls();
        return;
      }
    }
  }
  flushToolCalls();
}
