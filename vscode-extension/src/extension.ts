import * as vscode from "vscode";
import { RouterChatProvider, SECRET_KEY, VENDOR, cleanKey, routerUrl } from "./provider";

export function activate(context: vscode.ExtensionContext): void {
  const provider = new RouterChatProvider(context.secrets);

  context.subscriptions.push(
    vscode.lm.registerLanguageModelChatProvider(VENDOR, provider),

    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("llmRouter")) provider.refresh();
    }),

    vscode.commands.registerCommand("llmRouter.manage", async () => {
      const pick = await vscode.window.showQuickPick(
        [
          { label: "$(link) Set router address", id: "url" },
          { label: "$(key) Set API key", id: "key" },
          { label: "$(list-unordered) Edit model list", id: "models" },
          { label: "$(pulse) Check connection", id: "check" },
        ],
        { title: "LLM Router" },
      );
      if (!pick) return;
      if (pick.id === "url") await vscode.commands.executeCommand("workbench.action.openSettings", "llmRouter.baseUrl");
      else if (pick.id === "key") await vscode.commands.executeCommand("llmRouter.setApiKey");
      else if (pick.id === "models") await vscode.commands.executeCommand("workbench.action.openSettings", "llmRouter.models");
      else await vscode.commands.executeCommand("llmRouter.checkConnection");
    }),

    vscode.commands.registerCommand("llmRouter.setApiKey", async () => {
      const key = await vscode.window.showInputBox({
        title: "LLM Router API key",
        prompt: "Stored in VS Code's secret storage. Leave empty if the router has no key.",
        password: true,
        ignoreFocusOut: true,
      });
      if (key === undefined) return;
      if (cleanKey(key)) await context.secrets.store(SECRET_KEY, cleanKey(key));
      else await context.secrets.delete(SECRET_KEY);
      provider.refresh();
    }),

    vscode.commands.registerCommand("llmRouter.clearApiKey", async () => {
      await context.secrets.delete(SECRET_KEY);
      void vscode.window.showInformationMessage("LLM Router API key cleared.");
    }),

    vscode.commands.registerCommand("llmRouter.checkConnection", async () => {
      const url = routerUrl("/health");
      try {
        const res = await fetch(url, { signal: AbortSignal.timeout(5000) });
        if (!res.ok) {
          void vscode.window.showWarningMessage(`LLM Router answered ${res.status} at ${url}`);
          return;
        }
        // /health is open; /dashboard sits behind the same key check as the API.
        const key = cleanKey((await context.secrets.get(SECRET_KEY)) ?? "");
        const auth = await fetch(routerUrl("/dashboard"), {
          headers: key ? { authorization: `Bearer ${key}` } : {},
          signal: AbortSignal.timeout(5000),
        });
        if (auth.status === 401) {
          void vscode.window.showErrorMessage(
            `Router reachable at ${url}, but it rejected ${key ? `the stored key (${key.length} chars)` : "the request: no key stored"}. Run "LLM Router: Set API Key" with the bare key (no "Bearer " prefix).`,
          );
        } else {
          void vscode.window.showInformationMessage(`LLM Router reachable at ${url}; key ${key ? "accepted" : "not required"} (HTTP ${auth.status}).`);
        }
      } catch (err) {
        void vscode.window.showErrorMessage(
          `Cannot reach ${url}: ${err instanceof Error ? err.message : err}. Is Tailscale connected, and is the router listening on the tailnet address?`,
        );
      }
    }),
  );
}

export function deactivate(): void {}
