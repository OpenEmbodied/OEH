"""Expert candidates, admitted actions and actual receipts are distinct evidence."""
from .records import RecordStore
from .store_service import ACTION_STAGES  # the Service Definition `memory.store` owns the stage vocabulary


class ActionHistory(RecordStore):
    STAGES = set(ACTION_STAGES)

    def record(self, stage, *, request_id, time_s=None, **evidence):
        if stage not in self.STAGES:
            raise ValueError("unknown action history stage")
        return self.append({"stage": stage, "request_id": request_id, "evidence": evidence}, time_s=time_s)
