"""Read RoboDojo's physics counter without stepping, rendering or scoring.

Verified against RoboDojo 09bd5f5 CustomDirectRLEnv.sim_step: the counter
increments for each sim.step, including interpolation and settling substeps.
The first policy observation, after setup, defines zero. A new gateway is required
for a new episode. No action-count or wall-clock fallback is permitted.
"""
from decimal import Decimal
import uuid
from .memory.memory_time import CLOCK_SCHEMA, validate_clock


class RoboDojoClock:
    def __init__(self, env):
        self.env = env
        self.origin = None
        self.epoch = uuid.uuid4().hex
        self.last = None

    def sample(self):
        sim = self.env.sim
        tick, dt = sim._sim_step_counter, float(sim.physics_dt)
        if self.origin is None:
            self.origin = tick
        value = validate_clock({"schema": CLOCK_SCHEMA, "source": "robodojo.physics_counter",
            "epoch": self.epoch, "origin_tick": self.origin, "physics_tick": tick,
            "physics_dt_s": dt, "sim_time_s": float(Decimal(tick - self.origin) * Decimal(str(dt)))})
        if self.last and (tick < self.last["physics_tick"] or dt != self.last["physics_dt_s"]):
            raise ValueError("RoboDojo physics reset/period changed inside episode")
        self.last = value
        return value
