#!/usr/bin/env python3
"""A stand-in ``claude`` CLI for the review teacher's tests (stream-json in and out, scripted turns).

Invoked as ``fake_claude_code.py STATE_DIR <claude arguments>`` (the teacher scrubs the environment, so the script's
own settings live in STATE_DIR):

plan.json     JSON list, one entry per turn across processes (the last entry repeats):
              {"mode": "student", "steps": 3}  structured output with a valid decision for the turn's packet;
              {"limit": true}                  a rejected rate-limit event and an error result naming the usage limit;
              {"crash": true}                  the process exits before the turn's result;
              {"text": "..."}                  a successful turn without structured output;
              {"error_text": "..."}            a failed turn with that text and no status or rate-limit event;
              {"model": "other"}               the init line reports another model.
limited       newline-separated CLAUDE_CONFIG_DIR values at their usage limit (every turn as {"limit": true}).
signed_out    newline-separated CLAUDE_CONFIG_DIR values ``auth status`` reports as signed out.
requests.jsonl  one line per user turn: argv, the login, the environment's keys, the content (image data elided).
"""
import json
import os
import sys
import uuid
from pathlib import Path

STATE = Path(sys.argv[1])
ARGS = sys.argv[2:]
HOME = os.environ.get("CLAUDE_CONFIG_DIR", "")


def lines(name):
    path = STATE / name
    return [line.strip() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def arg(flag):
    return ARGS[ARGS.index(flag) + 1] if flag in ARGS else None


def emit(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


if ARGS[:2] == ["auth", "status"]:
    print(json.dumps({"loggedIn": HOME not in lines("signed_out"), "authMethod": "claude.ai",
                      "apiProvider": "firstParty", "configDirectory": HOME}))
    sys.exit(0)

PLAN = json.loads((STATE / "plan.json").read_text()) if (STATE / "plan.json").exists() else [{"mode": "student",
                                                                                              "steps": 3}]
session = arg("--session-id") or arg("--resume")
transcript = Path(HOME, "projects", "-fake-cwd", f"{session}.jsonl")
if arg("--resume") and not transcript.exists():
    emit({"type": "result", "subtype": "error_during_execution", "is_error": True, "api_error_status": None,
          "result": f"No conversation found with session ID: {session}", "session_id": session})
    sys.exit(1)
transcript.parent.mkdir(parents=True, exist_ok=True)


def next_turn():
    counter = STATE / "turns"
    count = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(count + 1))
    return PLAN[min(count, len(PLAN) - 1)]


def packet_of(content):
    for block in reversed(content):
        if block.get("type") == "text" and block["text"].startswith("{"):
            data = json.loads(block["text"])
            if "student_proposal" in data:
                return data
    return None


def decision(packet, step):
    arm = {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0], "gripper": "keep"}
    target = {name: {"position": packet["current_eef"][name]["position"],
                     "quaternion_wxyz": packet["current_eef"][name]["quaternion_wxyz"], "gripper_closed": False}
              for name in ("left", "right")}
    first = packet["native_step"] == 0 if "takeover" in packet else packet["decision"] == 0  # on_stall: nothing ran yet
    return {"request_id": packet["request_id"], "mode": step.get("mode", "student"), "steps": step.get("steps", 3),
            "reason": "fake claude", "edit": {"left": dict(arm), "right": dict(arm)}, "target": target,
            "assessment": {"task_progress": {"verified_completed": [], "currently_attempting": "reach",
                                             "remaining": ["place"]},
                           "current_subgoal": "reach", "execution_status": "not_started" if first else "progressing",
                           "execution_evidence": "views", "expected_next_intent": "approach",
                           "predicted_next_intent": "approach", "intent_status": "aligned",
                           "intent_evidence": "trajectory"}}


initialized = False
packet = None
for raw in sys.stdin:
    message = json.loads(raw)
    content = message["message"]["content"]
    packet = packet_of(content) or packet
    with open(STATE / "requests.jsonl", "a") as stream:
        stream.write(json.dumps({"argv": ARGS, "home": HOME, "env": sorted(os.environ),
                                 "content": [{**b, "source": "<image>"} if b.get("type") == "image" else b
                                             for b in content]}) + "\n")
    with open(transcript, "a") as stream:
        stream.write(json.dumps({"user": len(content)}) + "\n")
    step = {"limit": True} if HOME in lines("limited") else next_turn()
    if not initialized:
        emit({"type": "system", "subtype": "init", "session_id": session, "model": step.get("model", arg("--model")),
              "tools": ["StructuredOutput"]})
        initialized = True
    if step.get("crash"):
        sys.exit(2)
    if step.get("error_text"):
        emit({"type": "result", "subtype": "success", "is_error": True, "api_error_status": None,
              "result": step["error_text"], "session_id": session, "uuid": str(uuid.uuid4())})
        continue
    if step.get("limit"):
        emit({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "rateLimitType": "seven_day",
                                                              "resetsAt": 1790000000}})
        emit({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
              "result": "Claude AI usage limit reached", "session_id": session, "uuid": str(uuid.uuid4())})
        continue
    emit({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "rateLimitType": "five_hour",
                                                          "resetsAt": 1790000000,
                                                          "unifiedWindows": {"five_hour": {"utilization": 0.1}}}})
    structured = None if "text" in step else decision(packet, step)
    emit({"type": "result", "subtype": "success", "is_error": False, "api_error_status": None,
          "result": step.get("text") or json.dumps(structured), "structured_output": structured,
          "session_id": session, "uuid": str(uuid.uuid4()), "num_turns": 2, "duration_ms": 1200,
          "stop_reason": "tool_use", "terminal_reason": "completed", "total_cost_usd": 0.0123,
          "usage": {"input_tokens": 400, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 600,
                    "output_tokens": 50, "output_tokens_details": {"thinking_tokens": 20}}})
