#!/usr/bin/env python3
"""NOAUTH reconstruction fixture: one typed failed turn, then generic hold.
A stand-in ``codex app-server`` for the review teacher's tests: JSON-RPC over stdio, one thread, scripted turns.

FAKE_CODEX_PLAN   JSON list, one entry per turn across processes (the last entry repeats):
                  {"mode": "student", "steps": 3}  a valid decision for the packet in the turn's input (a re-ask
                                                   carries none: then for the last packet this process saw); an
                                                   edit/eef/home decision reports a misaligned next intent, its
                                                   edit moving the left arm by "delta" (default none);
                  {"error": "<codexErrorInfo>"}    the turn fails with that code;
                  {"text": "..."}                  the final message is that text;
                  {"sleep": s}                     the turn takes s seconds (interruptible);
                  "server_request": "<method>"     (with any of the above) the turn first sends that server request
                                                   (an approval, a tool call) and waits for the client's answer.
FAKE_CODEX_LIMITED  comma-separated CODEX_HOME values at their usage limit: every turn fails with usageLimitExceeded
                  and account/rateLimits/read reports the limit reached.
FAKE_CODEX_CREDITS  comma-separated CODEX_HOME values with usable credits: their reading carries credits.hasCredits
                  true and, at the limit, their turns still run (served on credits).
FAKE_CODEX_STATE  a directory: the turn and launch counters (shared by successive processes) and requests.jsonl
                  (method, params without image data), for the tests to read.
FAKE_CODEX_INIT_HANG  the first N processes never answer `initialize` (a slow or stuck start).
FAKE_CODEX_WIRE   set: also write wire.jsonl, everything the client sent, verbatim (one {"process": {argv, env}} line
                  per start, then {"recv": message} per line read), for the Rust/Python parity test.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

STATE = Path(os.environ["FAKE_CODEX_STATE"])
PLAN = json.loads(os.environ.get("FAKE_CODEX_PLAN", '[{"mode": "student", "steps": 3}]'))
HOME = os.environ.get("CODEX_HOME", "")
LIMITED = [h for h in os.environ.get("FAKE_CODEX_LIMITED", "").split(",") if h]
CREDITS = [h for h in os.environ.get("FAKE_CODEX_CREDITS", "").split(",") if h]
MODELS = os.environ.get("FAKE_CODEX_MODELS", "gpt-6-luna,gpt-6-astra").split(",")
lock = threading.Lock()
interrupted = threading.Event()
answered = threading.Event()
WIRE = STATE / "wire.jsonl" if os.environ.get("FAKE_CODEX_WIRE") else None
last_packet = None
totals = {"inputTokens": 0, "cachedInputTokens": 0, "outputTokens": 0, "reasoningOutputTokens": 0, "totalTokens": 0}


def send(message):
    with lock:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def log(method, params):
    def strip(value):
        if isinstance(value, dict):
            return {k: ("<data url>" if k == "url" else strip(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    with open(STATE / "requests.jsonl", "a") as stream:
        stream.write(json.dumps({"method": method, "home": HOME, "params": strip(params)}) + "\n")


def wire(record):
    if WIRE is not None:
        with open(WIRE, "a") as stream:
            stream.write(json.dumps(record) + "\n")


def next_turn():
    counter = STATE / "turns"
    count = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(count + 1))
    return PLAN[min(count, len(PLAN) - 1)]


PUBLIC_STATES = {}
def packet_of(items):
    found = None
    for item in items:
        if item.get("type") == "text" and item["text"].startswith("{"):
            data = json.loads(item["text"])
            if "student_proposal" in data:
                found = data
            state = data.get("state_context", {})
            packet = state.get("framework_context", {})
            if packet.get("request_id"):
                pose = packet.get("current_eef")
                if isinstance(pose, dict) and set(pose) == {"context_state_ref"}:
                    packet["current_eef"] = PUBLIC_STATES[pose["context_state_ref"]]
                elif state.get("context_state_id") and pose is not None:
                    PUBLIC_STATES[state["context_state_id"]+"/framework_context/current_eef"] = pose
                found = packet
    return found


def decision(packet, mode, steps, delta=None):
    arm = {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}
    target = {a: {"position": packet["current_eef"][a]["position"],
                  "quaternion_wxyz": packet["current_eef"][a]["quaternion_wxyz"], "gripper_closed": False}
              for a in ("left", "right")}
    first = not packet.get("task_started", packet.get("native_step", 0) > 0)
    edit = {"left": dict(arm), "right": dict(arm)}
    if delta is not None:
        edit["left"]["delta_position"] = list(delta)
    return {"request_id": packet["request_id"], "mode": mode, "steps": steps, "reason": "scripted by the fake codex",
            "edit": edit, "target": target,
            "assessment": {"task_progress": {"verified_completed": [], "currently_attempting": "reach",
                                             "remaining": ["place"]},
                           "current_subgoal": "reach", "execution_status": "not_started" if first else "progressing",
                           "execution_evidence": "views", "expected_next_intent": "approach",
                           "predicted_next_intent": "approach",
                           "intent_status": "aligned" if mode == "student" else "misaligned",
                           "intent_evidence": "trajectory"}}


def limits(reached, credits=False):
    made = {"limitId": "codex", "planType": "pro", "rateLimitReachedType": "usage_limit" if reached else None,
            "primary": {"usedPercent": 100 if reached else 40, "windowDurationMins": 10080, "resetsAt": 1791046774},
            "secondary": None}
    if credits:  # the shape account/rateLimits/read reports (formal-run-log 2026-10-02 15:58Z)
        made["credits"] = {"hasCredits": True, "unlimited": False, "balance": "62239.00"}
    return made


def run_turn(thread_id, turn_id, items):
    global last_packet
    last_packet = packet_of(items) or last_packet
    plan = next_turn()
    notify = lambda method, params: send({"jsonrpc": "2.0", "method": method, "params": params})
    notify("turn/started", {"threadId": thread_id, "turn": {"id": turn_id, "status": "inProgress"}})
    if HOME in LIMITED and HOME not in CREDITS:
        plan = {"error": "usageLimitExceeded"}
    end = time.monotonic() + plan.get("sleep", 0)
    while time.monotonic() < end and not interrupted.is_set():
        time.sleep(0.05)
    if plan.get("server_request") and not interrupted.is_set():
        answered.clear()
        send({"jsonrpc": "2.0", "id": f"srv-{turn_id}", "method": plan["server_request"],
              "params": {"threadId": thread_id, "turnId": turn_id, "itemId": "call-1"}})
        answered.wait(5)
    if interrupted.is_set():
        interrupted.clear()
        notify("turn/completed", {"threadId": thread_id, "turn": {"id": turn_id, "status": "interrupted", "items": []}})
        return
    if "error" in plan:
        # Deliberately partial usage before failure: not a final billing receipt.
        totals["inputTokens"] += 17
        totals["outputTokens"] += 3
        totals["totalTokens"] += 20
        notify("thread/tokenUsage/updated", {"threadId":thread_id, "turnId":turn_id,
            "tokenUsage":{"total":dict(totals), "last":{"inputTokens":17,"outputTokens":3,"totalTokens":20}}})
        notify("turn/completed", {"threadId": thread_id, "turn": {
            "id": turn_id, "status": "failed", "items": [],
            "error": {"message": f"fixture {plan['error']}", "codexErrorInfo": plan["error"]}}})
        return
    text = plan.get("text")
    if text is None:
        mode = plan.get("mode", "hold")
        action = decision(last_packet, mode, 1)
        action.update(candidate_id=None, edit=None)
        if mode == "hold": action["target"] = None
        update, binding, after = None, None, []
        if mode == "eef":
            semantic = next(json.loads(i["text"])["semantic_context"] for i in items if i.get("type") == "text" and i.get("text", "").startswith("{") and "semantic_context" in json.loads(i["text"]))
            update = {"update_id":"prefix-prepare", "expected_revision":semantic["revision"], "operations":[{"operation":"prepare", "node_id":"current", "achievement_condition":"Synthetic same-pose transport prerequisite only.", "required_evidence":["public observations"]}]}
            binding = {"node_id":"current", "revision":semantic["revision"]+1}
            if plan.get("after_query"):
                after = [{"kind":"query_wam", "query_id":"prefix-query", "subgoal":"Read-only controlled proposal", "reason":"CPU integration verification; do not execute implicitly"}]
        if mode == "reset":
            action = {"kind":"context_control", "operation":"reset", "request_id":last_packet["request_id"],
                "expected_epoch":plan["epoch"], "reason":"Controlled unconfirmed reset seed boundary",
                "execution_history_start_time_s":plan["execution_history_start_time_s"]}
        text = json.dumps(dict(action=action, stmem_working_set=None, memory_update=None, memory_query=[], semmem_update=update, task_binding=binding, after_action=after))
    for key, value in (("inputTokens", 1000), ("cachedInputTokens", 600), ("outputTokens", 50),
                       ("reasoningOutputTokens", 20), ("totalTokens", 1050)):
        totals[key] += value
    if plan.get("compaction") == "item":
        notify("item/completed", {"threadId": thread_id, "turnId": turn_id, "item": {"type": "contextCompaction"}})
    elif plan.get("compaction") == "event":
        notify("thread/compacted", {"threadId": thread_id, "turnId": turn_id})
    notify("item/completed", {"threadId": thread_id, "turnId": turn_id, "item": {"type": "reasoning", "id": "r"}})
    notify("item/completed", {"threadId": thread_id, "turnId": turn_id,
                              "item": {"type": "agentMessage", "id": "m", "text": text, "phase": "final_answer"}})
    notify("thread/tokenUsage/updated", {"threadId": thread_id, "turnId": turn_id,
                                         "tokenUsage": {"total": dict(totals), "last": {}}})
    notify("account/rateLimits/updated", {"rateLimits": limits(False)})
    notify("turn/completed", {"threadId": thread_id, "turn": {"id": turn_id, "status": "completed", "items": [],
                                                              "durationMs": 5}})


def main():
    turns = 0
    wire({"process": {"argv": sys.argv[1:], "env": dict(os.environ)}})
    for line in sys.stdin:
        message = json.loads(line)
        wire({"recv": message})
        method, params, identifier = message.get("method"), message.get("params") or {}, message.get("id")
        if identifier is None:
            continue  # notifications (initialized)
        if method is None:  # the client's answer to a server request
            answered.set()
            continue
        log(method, params)
        reply = lambda result: send({"jsonrpc": "2.0", "id": identifier, "result": result})
        if method == "initialize":
            launches = STATE / "launches"
            count = int(launches.read_text()) if launches.exists() else 0
            launches.write_text(str(count + 1))
            if count < int(os.environ.get("FAKE_CODEX_INIT_HANG", "0")):
                continue  # this process never answers the handshake
            reply({"codexHome": HOME})
        elif method == "model/list":
            reply({"data": [{"id": m} for m in MODELS]})
        elif method == "account/rateLimits/read":
            reply({"rateLimits": limits(HOME in LIMITED, HOME in CREDITS)})
        elif method in ("thread/start", "thread/resume"):
            if method == "thread/start":
                # Real tokenUsage totals are per thread, not per peer process.
                # A Context reset opens a new thread in the existing process.
                for key in totals: totals[key] = 0
            thread_id = params.get("threadId") or "thread-" + str(os.getpid())
            reply({"thread": {"id": thread_id, "path": str(STATE / f"rollout-{thread_id}.jsonl")},
                   "model": params.get("model"), "reasoningEffort": params["config"]["model_reasoning_effort"]})
        elif method == "turn/start":
            turns += 1
            turn_id = f"turn-{os.getpid()}-{turns}"
            reply({"turn": {"id": turn_id, "status": "inProgress"}})
            threading.Thread(target=run_turn, args=(params["threadId"], turn_id, params["input"]), daemon=True).start()
        elif method == "turn/interrupt":
            interrupted.set()
            reply({})
        else:
            send({"jsonrpc": "2.0", "id": identifier, "error": {"code": -32601, "message": f"no {method}"}})


if __name__ == "__main__":
    main()
