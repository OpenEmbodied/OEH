"""Review mode's action-prefix replay (``review.replay_prefix``): the same-state retry test bed.

A finished Review attempt is cut at a packet boundary N (a native step at which a teacher packet was built). Its first N
executed rows, grouped by the decisions that produced them, go into a prefix file (``build_prefix``). A fresh attempt
configured with ``review.replay_prefix: {file, native_steps: N}`` executes those rows as harness actions, decision by
decision, through the same kernel admission and native gate as any harness action (hold, fallback), without asking
OpenWAM for a chunk or the teacher for a decision; the review state (decision index, counters, previous-result record,
gripper ledger) and the review guard are driven with the original packets and decisions, so the first live packet at
step N carries the bookkeeping the original packet N carried. From step N on the attempt is ordinary review mode
(OpenWAM's chunk, the real teacher).

Absent ``review.replay_prefix`` nothing here runs: the validated review block, every packet, event and the identity are
as before (the runtime's ``replay`` is None and no branch below is taken).

What the replay restores and what it does not:
- restored: the simulator state (the rows are the original executed rows; RoboDojo replays them deterministically,
  experiments/gen-experience/same-state-retry), ``native_step``, ``counters``, ``previous_result`` (with the original
  assessment), the gripper command ledger (``current_eef.*.gripper_command``), the episode-start poses, the guard's
  accounting (every original packet is fed to ``ReviewGuard.at_packet`` in order), the trajectory preview's history
  thumbnails (the original packets' ``NNNN-cam_head.png``) and the teacher's first-packet task context (sent with the
  first live packet, since the teacher's conversation starts there).
- not restored: the teacher's conversation (its earlier packets, answers and reasoning), OpenWAM's own state (it keeps
  only the latest observation, so nothing is lost there), the guard's refusal counters (summary only; the original
  refusals are not replayed) and the attempt's wall clock.

Prefix file (``oeh.review.replay_prefix.v1``)::

    {"schema": ..., "native_steps": N, "handover_decision": D, "packets_dir": "<original teacher/packets>",
     "source": {...}, "packets": [{"decision": d, "request_id": ..., "native_step": s, "packet": <original packet>,
                                   "segments": [{"kind": "hold" | "decision", "source": "teacher" | "harness",
                                                 "intent": <original intent params>, "native_step": s0,
                                                 "rows": [<native rows>], "assessment": ..., "trigger": ...}]}]}

Packets are the original's 0..D-1 in order; each packet's segments are what executed on it (holds, then the decision
or the fallback), in order; the segments' rows, concatenated, are rows 0..N-1 of the original attempt.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import json
from pathlib import Path

SCHEMA = "oeh.review.replay_prefix.v1"
KEYS = {"file", "native_steps"}


def validate_replay_prefix(value) -> dict:
    """``review.replay_prefix``: the prefix file (absolute path) and the handover step. Types only; the file is read
    when the runtime starts (``ReplayPrefix.load``)."""
    if not isinstance(value, Mapping) or set(value) != KEYS:
        raise ValueError(f"review.replay_prefix takes exactly {sorted(KEYS)}")
    if not isinstance(value["file"], str) or not Path(value["file"]).is_absolute():
        raise ValueError("review.replay_prefix.file must be an absolute path")
    if type(value["native_steps"]) is not int or value["native_steps"] < 1:
        raise ValueError("review.replay_prefix.native_steps must be a positive integer")
    return {"file": value["file"], "native_steps": value["native_steps"]}


# --------------------------------------------------------------------------------------------------------------
# Building a prefix from a finished attempt.

def build_prefix(events, packets_dir, native_steps: int, source: Mapping | None = None) -> dict:
    """The prefix of a finished review attempt up to ``native_steps``, from its policy events (``events.jsonl`` rows,
    in order: ``policy_intent``, ``oeh_receipt``, ``action_executed``, ``teacher_packet``) and its teacher packets
    directory. ``native_steps`` must be the native step of one of its packets (a decision boundary)."""
    packets_dir = Path(packets_dir)
    decisions = {}  # request_id -> decision index
    packet_steps = {}  # decision index -> native step
    segments = []
    current = None
    for event in events:
        kind, payload = event["kind"], event["payload"]
        if kind == "teacher_packet":
            decisions[payload["request_id"]] = payload["decision"]
            packet_steps[payload["decision"]] = payload["native_step"]
        elif kind == "policy_intent":
            params = payload["params"]
            if payload.get("brain") not in ("teacher", "fast") or payload.get("request_id") is None:
                raise ValueError(f"policy_intent of brain {payload.get('brain')!r} is not a review decision")
            current = {"kind": "hold" if params["mode"] == "hold" else "decision",
                       "source": "teacher" if payload["brain"] == "teacher" else "harness",
                       "request_id": payload["request_id"], "intent": copy.deepcopy(params), "native_step": None,
                       "rows": []}
            segments.append(current)
        elif kind == "oeh_receipt":
            if current is None:
                raise ValueError("a receipt before any review intent")
            if current["native_step"] is None:
                current["native_step"] = payload["native_step"]
        elif kind == "action_executed":
            current["rows"].append(copy.deepcopy(payload["action"]))
    handover = [d for d, s in packet_steps.items() if s == native_steps]
    if len(handover) != 1:
        raise ValueError(f"native_steps {native_steps} is not the step of exactly one teacher packet")
    handover = handover[0]
    if sorted(packet_steps) != list(range(max(packet_steps) + 1)):
        raise ValueError("teacher packets are not contiguous")
    # Cut the executed segments at the boundary and attach them to their packets.
    by_packet = {d: [] for d in range(handover)}
    total = 0
    for segment in segments:
        if total >= native_steps:
            break
        if not segment["rows"]:
            continue  # a refused or failed intent executed nothing
        if segment["native_step"] != total:
            raise ValueError(f"executed rows are not contiguous at native step {total}")
        total += len(segment["rows"])
        if total > native_steps:
            raise ValueError(f"native_steps {native_steps} falls inside a decision ({segment['native_step']}-{total})")
        decision = decisions.get(segment["request_id"])
        if decision is None or decision >= handover:
            raise ValueError(f"intent {segment['request_id']} belongs to no packet before the boundary")
        by_packet[decision].append({k: v for k, v in segment.items() if k != "request_id"})
    if total != native_steps:
        raise ValueError(f"the attempt executed {total} rows before its last intent, not {native_steps}")
    packets = []
    request_ids = {d: r for r, d in decisions.items()}
    for d in range(handover):
        packet = json.loads((packets_dir / f"{d:04d}.json").read_text(encoding="utf-8"))
        following = json.loads((packets_dir / f"{d + 1:04d}.json").read_text(encoding="utf-8"))
        previous = following.get("previous_result") or {}
        for segment in by_packet[d]:
            if segment["kind"] != "decision":
                continue
            if (previous.get("decision") != d or previous.get("mode") != segment["intent"]["mode"]
                    or previous.get("requested_steps") != segment["intent"]["steps"]
                    or previous.get("executed_steps") != len(segment["rows"])
                    or previous.get("source") != segment["source"]):
                raise ValueError(f"packet {d + 1}'s previous_result does not describe the decision executed on "
                                 f"packet {d}")
            segment["assessment"] = previous.get("assessment")
            segment["trigger"] = previous.get("takeover_trigger")
        if packet.get("decision") != d or packet.get("request_id") != request_ids[d]:
            raise ValueError(f"packet file {d:04d}.json is not decision {d}")
        packets.append({"decision": d, "request_id": request_ids[d], "native_step": packet_steps[d],
                        "packet": packet, "segments": by_packet[d]})
    return {"schema": SCHEMA, "native_steps": native_steps, "handover_decision": handover,
            "packets_dir": str(packets_dir), "source": dict(source or {}), "packets": packets}


# --------------------------------------------------------------------------------------------------------------
# Running one.

class ReplayPrefix:
    """A loaded prefix and where the replay stands. Touched only on the runtime's event loop."""

    def __init__(self, data: Mapping, native_steps: int):
        if data.get("schema") != SCHEMA:
            raise ValueError("unknown replay prefix schema")
        if data["native_steps"] != native_steps:
            raise ValueError(f"review.replay_prefix.native_steps {native_steps} differs from the file's "
                             f"{data['native_steps']}")
        self.native_steps = int(native_steps)
        self.handover_decision = int(data["handover_decision"])
        self.packets_dir = Path(data["packets_dir"]) if data.get("packets_dir") else None
        self.packets = list(data["packets"])
        if [p["decision"] for p in self.packets] != list(range(self.handover_decision)):
            raise ValueError("replay prefix packets are not decisions 0..handover-1 in order")
        self.units = []  # (packet entry, segment) in execution order
        step = 0
        for entry in self.packets:
            for segment in entry["segments"]:
                if segment["native_step"] != step or not segment["rows"]:
                    raise ValueError(f"replay prefix rows are not contiguous at native step {step}")
                step += len(segment["rows"])
                self.units.append((entry, segment))
        if step != self.native_steps:
            raise ValueError(f"replay prefix rows end at native step {step}, not {self.native_steps}")
        self.fed = 0  # packets fed to the guard and the decision index
        self.position = 0  # next unit
        self.current = None  # (request_id, segment) handed to the motion plugin
        self.handed_over = False  # the first live packet was built
        self.history_seeded = False

    @classmethod
    def load(cls, cfg: Mapping) -> "ReplayPrefix":
        data = json.loads(Path(cfg["file"]).read_text(encoding="utf-8"))
        return cls(data, cfg["native_steps"])

    @property
    def done(self) -> bool:
        return self.position >= len(self.units)

    def pending(self, step: int) -> bool:
        """Whether the replay has a segment to execute at this native step."""
        if self.done:
            return False
        expected = self.units[self.position][1]["native_step"]
        if step != expected:
            raise RuntimeError(f"replay prefix expects native step {expected}, the gate is at {step}")
        return True

    def next_unit(self):
        entry, segment = self.units[self.position]
        self.position += 1
        return entry, segment

    def packets_to_feed(self, entry) -> list:
        """The original packets not yet accounted for, up to and including ``entry``'s."""
        out = []
        while self.fed <= entry["decision"]:
            out.append(self.packets[self.fed])
            self.fed += 1
        return out

    def remaining_packets(self) -> list:
        """Packets after the last executed segment's (abandoned ones, say): fed before the handover."""
        out = self.packets[self.fed:]
        self.fed = len(self.packets)
        return out

    def history(self) -> list:
        """exp/same-state-retry seeded the trajectory preview's history thumbnails here; this tree (R08's Review) has
        no trajectory preview, so there is nothing to seed."""
        return []

    def summary(self) -> dict:
        return {"native_steps": self.native_steps, "handover_decision": self.handover_decision,
                "units": len(self.units), "executed_units": self.position, "handed_over": self.handed_over}


def main(argv=None) -> int:
    """``python -m oeh_policy.review_replay <events.jsonl> <packets dir> <native_steps> <out.json> [key=value ...]``:
    write a prefix file from a finished attempt's policy events and teacher packets."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 4:
        print(main.__doc__, file=sys.stderr)
        return 2
    events_path, packets_dir, native_steps, out = args[:4]
    source = dict(item.split("=", 1) for item in args[4:])
    source.setdefault("events", str(Path(events_path).resolve()))
    events = [json.loads(line) for line in Path(events_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    prefix = build_prefix(events, packets_dir, int(native_steps), source)
    Path(out).write_text(json.dumps(prefix, indent=None, sort_keys=True) + "\n", encoding="utf-8")
    print(f"prefix: {len(prefix['packets'])} packets, {sum(len(e['segments']) for e in prefix['packets'])} segments, "
          f"{prefix['native_steps']} rows, handover decision {prefix['handover_decision']} -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
