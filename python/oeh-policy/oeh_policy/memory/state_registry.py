"""Read-only snapshots of public framework and machine state.

The live kernel StateRegistry remains authoritative. This store neither registers
capabilities nor mutates kernel state; Context owns model-visible projection.
"""
from ..contracts import STATE, plain
from .records import RecordStore
from .store_service import DECISION_SCHEMA, MEMORY_FIELDS


# native_step is an execution counter, never a time index.
# This record is a current public decision view, not an execution ledger.
# ActionHistory owns candidate/receipt history; the kernel remains authoritative.


class StateRegistry(RecordStore):
    def observe(self, packet, observation):
        return self.append({"decision_snapshot_schema": DECISION_SCHEMA,
            "request_id": packet.get("request_id"),
            "observation_id": packet.get("observation_id"),
            "framework": {k: plain(v) for k, v in packet.items()
                          if k not in MEMORY_FIELDS},
            "scene_frame_ref": {k: packet["scene_frame"][k] for k in ("frame_id", "sim_time")
                                if k in packet["scene_frame"]} if packet.get("scene_frame") else None,
            "machine_state": {k: plain(v) for k, v in (observation or {}).get("state", {}).items()
                              if k in STATE}}, time_s=packet.get("sim_time_s"))
