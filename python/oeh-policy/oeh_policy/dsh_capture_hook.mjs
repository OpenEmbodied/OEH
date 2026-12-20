// Record-only capture of what DSH's Codex route puts on the wire (oeh_policy.dsh_teacher, smoke and parity checks).
// Loaded with node --import; it registers dsh_capture_loader.mjs, which patches one line of pi-ai's Codex Responses
// adapter to append one JSON line per request to $OEH_DSH_CAPTURE. No behaviour change; no headers are recorded.
import { register } from "node:module";
register(new URL("./dsh_capture_loader.mjs", import.meta.url));
