// See dsh_capture_hook.mjs. Per request: time, delta (previous_response_id set), sent/full bytes and items, and the
// newest tool result as the model receives it: its text in full and the sha256 of each image. Never headers or tokens.
const TARGET = "/@earendil-works/pi-ai/dist/api/openai-codex-responses.js";
// Two anchors: every request (any transport, before it is sent) and the WebSocket send (delta or full).
const LINE = "    const requestBody = useCachedContext && entry ? buildCachedWebSocketRequestBody(entry, fullBody) : fullBody;";
const REQ = "            const bodyJson = JSON.stringify(body);";
// Third anchor: every response, both transports, before success is asserted: the provider-reported usage.
const RES = "function assertSuccessfulOutput(output) {";
// Fourth anchor (rule 54, smoke gdsh09b): a WebSocket that fails after the reply stream started (the server closed it,
// e.g. 1012 restart) puts the session on SSE for good, so every later request would be a full SSE body. DSH's retry
// (retryPolicy) re-runs the step; this keeps that retry and the steps after it on the WebSocket: the retry reconnects
// with one full send, then deltas resume. A failure before the stream started keeps pi-ai's SSE fallback unchanged.
const FAIL = "                        recordWebSocketFailure(cacheSessionId, error);\n                        if (websocketStarted) {";
const TAIL = `
let __oehLastCompaction = false;
function __oehUsage(output) {
  try {
    const fs = process.getBuiltinModule("node:fs"), u = output?.usage ?? {};
    fs.appendFileSync(process.env.OEH_DSH_CAPTURE, JSON.stringify({ t: Date.now(), kind: "usage",
      compaction: __oehLastCompaction, stopReason: output?.stopReason, input: u.input ?? 0, output: u.output ?? 0,
      cacheRead: u.cacheRead ?? 0, cacheWrite: u.cacheWrite ?? 0, totalTokens: u.totalTokens ?? 0 }) + "\\n");
  } catch {}
}
function __oehClosed(error) {
  try {
    const fs = process.getBuiltinModule("node:fs");
    fs.appendFileSync(process.env.OEH_DSH_CAPTURE, JSON.stringify({ t: Date.now(), kind: "ws_closed",
      code: error?.code ?? error?.closeCode ?? null, message: String(error?.message ?? error).slice(0, 200) }) + "\\n");
  } catch {}
}
function __oehCapture(requestBody, fullBody, kind) {
  try {
    const fs = process.getBuiltinModule("node:fs"), crypto = process.getBuiltinModule("node:crypto");
    const input = fullBody.input ?? [];
    let newest = null;
    for (let i = input.length - 1; i >= 0; i--) if (input[i]?.type === "function_call_output") { newest = input[i]; break; }
    let text = null, images = [];
    if (newest) {
      const out = typeof newest.output === "string" ? [{ type: "input_text", text: newest.output }] : (newest.output ?? []);
      text = out.filter(p => p.type === "input_text").map(p => p.text).join("");
      images = out.filter(p => p.type === "input_image").map(p => {
        const m = /^data:([^;]+);base64,(.*)$/s.exec(p.image_url ?? "");
        return m ? { mime: m[1], sha256: crypto.createHash("sha256").update(Buffer.from(m[2], "base64")).digest("hex") } : { mime: null };
      });
    }
    const last = input[input.length - 1];
    const compaction = last?.role === "user" && (last.content ?? []).some(c => (c.text ?? "").includes("acting as a compaction engine"));
    if (kind === "request") __oehLastCompaction = compaction;
    fs.appendFileSync(process.env.OEH_DSH_CAPTURE, JSON.stringify({ t: Date.now(), kind, delta: !!requestBody.previous_response_id,
      sentItems: requestBody.input?.length, fullItems: input.length, sentBytes: JSON.stringify(requestBody).length,
      fullBytes: JSON.stringify(fullBody).length, imagesInHistory: JSON.stringify(input).split("data:image/").length - 1,
      compaction, newestText: text, newestImages: images }) + "\\n");
  } catch {}
}
`;
export async function load(url, context, next) {
  const r = await next(url, context);
  if (!url.endsWith(TARGET) || !process.env.OEH_DSH_CAPTURE) return r;
  const src = String(r.source);
  if (!src.includes(LINE) || !src.includes(REQ) || !src.includes(RES) || !src.includes(FAIL)) throw new Error("oeh dsh capture: anchor not found in " + TARGET);
  return { ...r, source: src.replace(REQ, `${REQ}\n            __oehCapture(body, body, "request");`)
    .replace(LINE, `${LINE}\n    __oehCapture(requestBody, fullBody, "ws");`)
    .replace(RES, `${RES}\n    __oehUsage(output);`)
    .replace(FAIL, `${FAIL}\n                            websocketSseFallbackSessions.delete(cacheSessionId);\n                            __oehClosed(error);`) + TAIL, shortCircuit: true };
}
