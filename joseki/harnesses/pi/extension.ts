import path from "node:path";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "@sinclair/typebox";

const BASE_URL = (process.env.OPENAI_BASE_URL || "").replace(/\/+$/, "");
const API_KEY = process.env.OPENAI_API_KEY || "";

async function postAction(endpoint: string, body: Record<string, unknown> = {}): Promise<any> {
  const res = await fetch(`${BASE_URL}${endpoint}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${API_KEY}`,
    },
    body: JSON.stringify(body),
  });
  const text = await res.text();
  try {
    return JSON.parse(text);
  } catch {
    return { ok: false, passed: false, output: text, message: text };
  }
}

async function getState(): Promise<any> {
  try {
    const res = await fetch(`${BASE_URL}/joseki/state`, {
      headers: { Authorization: `Bearer ${API_KEY}` },
    });
    return await res.json();
  } catch {
    return {};
  }
}

function isTrainPy(filePath: unknown, cwd: string): boolean {
  if (typeof filePath !== "string" || !filePath.trim()) return false;
  const resolved = path.resolve(cwd, filePath);
  return resolved === path.resolve(cwd, "train.py");
}

function isReadablePath(filePath: unknown, cwd: string): boolean {
  if (typeof filePath !== "string" || !filePath.trim()) return false;
  const resolved = path.resolve(cwd, filePath);
  const wsRoot = path.resolve(cwd);
  const envRoot = "/opt/joseki_env";
  return (
    resolved === wsRoot ||
    resolved.startsWith(wsRoot + path.sep) ||
    resolved === envRoot ||
    resolved.startsWith(envRoot + path.sep)
  );
}

export default function (pi: ExtensionAPI) {
  let submitted = false;

  // Enforce edit/write strictly on train.py, and read strictly within workspace + read-only joseki_env
  pi.on("tool_call", async (event, ctx) => {
    if (event.toolName === "edit" || event.toolName === "write") {
      const target = (event.input as { path?: string })?.path;
      if (!isTrainPy(target, ctx.cwd)) {
        return { block: true, reason: "Only train.py may be modified." };
      }
    } else if (event.toolName === "read") {
      const target = (event.input as { path?: string })?.path;
      if (!isReadablePath(target, ctx.cwd)) {
        return { block: true, reason: "Reads are restricted to the workspace and /opt/joseki_env." };
      }
    }
    return undefined;
  });

  // Stop the rollout cleanly once submitted or a stop limit is reached
  pi.on("turn_end", async (_event, ctx) => {
    if (submitted) {
      ctx.abort();
      return;
    }
    const st = await getState();
    if (st && st.should_stop) {
      ctx.abort();
    }
  });

  // Action 2: test — run train.py under remaining compute_budget and return raw output
  pi.registerTool({
    name: "test",
    label: "Test train.py",
    description: "Run train.py under the remaining compute budget and return stdout, stderr, and ONNX check.",
    promptSnippet: "test() — run train.py under compute_budget and return stdout/error",
    parameters: Type.Object({
      seed: Type.Optional(Type.Integer({ description: "Optional test seed (default 0)" })),
    }),
    async execute(_toolCallId, params) {
      const res = await postAction("/joseki/test", { seed: params?.seed ?? 0 });
      return {
        content: [{ type: "text", text: String(res.output || res.message || JSON.stringify(res)) }],
        details: res,
      };
    },
  });

  // Action 3: submit — grade train.py under train_budget; end rollout on pass, return error on fail
  pi.registerTool({
    name: "submit",
    label: "Submit train.py",
    description: "Grade train.py under the training budget. Ends the rollout if all seeds pass; returns error otherwise.",
    promptSnippet: "submit() — grade train.py under train_budget (ends rollout on pass)",
    parameters: Type.Object({}),
    async execute(_toolCallId, _params, _signal, _onUpdate, ctx) {
      const res = await postAction("/joseki/submit", {});
      if (res && res.passed) {
        submitted = true;
        ctx.abort();
      }
      return {
        content: [{ type: "text", text: String(res.message || JSON.stringify(res)) }],
        details: res,
      };
    },
  });
}
