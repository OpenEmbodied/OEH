"""Admitted intent conversion tests; synthetic inputs, no model or native robot."""
import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from oeh_vla.contracts import ActionSpace
from oeh_vla.executor import GovernedExecutor, StopAck
from oeh_vla.native_action import NativeActionPlugin
from oeh_vla.trajectory import CAMERAS


class Recorder:
    def __init__(self):
        self.events, self.proposals = [], []
    def append_event(self, **event):
        self.events.append(event)
    def append_proposal(self, proposal):
        self.proposals.append(proposal)
        return len(self.proposals)-1


async def fixture():
    rows, calls = [], []
    async def step(row):
        rows.append(row)
        return {"step": len(rows)}
    async def stop():
        return StopAck(True, True, "fixture stopped")
    executor = GovernedExecutor(SimpleNamespace(step=step, stop=stop),
        ActionSpace((-2.,)*6+(0.,)+(-2.,)*6+(0.,), (2.,)*6+(1.,)+(2.,)*6+(1.,), "fixture"),
        "sha256:"+"a"*64)
    await executor.reset("fixture")
    def infer(obs):
        calls.append(obs)
        raw=np.full((50,14),.1,np.float64)
        raw[:,[6,13]]=1.004
        return raw,.001
    records=Recorder()
    plugin=NativeActionPlugin(executor, SimpleNamespace(infer=infer), records,
                             on_proposal=lambda *_:None, on_result=lambda _:None)
    obs={**{key:np.zeros((4,6,3),np.uint8) for key in CAMERAS},
         "episode_id":"fixture","step_id":0,"states":np.zeros(14,np.float32),"instruction":"fixture task",
         "oracle_success":True,"object_positions":"privileged"}
    current=plugin.observe(obs)
    params=dict(observation_id=current.observation_id,subgoal="Pick up the bottle.",execute_steps=3)
    ctx=SimpleNamespace(cancelled=asyncio.Event(),heartbeat=lambda:None,trace_id="trace",exec_id="exec")
    return plugin, params, ctx, rows, calls, records, obs


@pytest.mark.asyncio
async def test_native_subgoal_and_prefix_drive_policy_without_oracle_input():
    plugin,params,ctx,rows,calls,records,obs=await fixture()
    obs["states"][0]=77  # Mutation after publication cannot change the selected snapshot.
    result=await plugin.act(params,ctx)
    assert result["executed_steps"]==3 and len(rows)==3
    assert set(calls[0])=={*CAMERAS,"states","instruction"}
    assert calls[0]["instruction"]==params["subgoal"] and calls[0]["states"][0]==0
    assert records.proposals[0]["actions"].shape==(50,14)
    assert records.proposals[0]["actions"][0,6]>1 and rows[0][6]==1
    assert records.events[0]["payload"]["trace_id"]=="trace"
    with pytest.raises(ValueError,match="consumed"):
        await plugin.act(params,ctx)
    assert len(calls)==1


@pytest.mark.asyncio
@pytest.mark.parametrize("updates",[{"observation_id":"wrong"},{"execute_steps":True},{"execute_steps":51},{"subgoal":""},{"unexpected":True}])
async def test_invalid_intents_make_no_inference_or_actions(updates):
    plugin,params,ctx,rows,calls,*_=await fixture()
    params.update(updates)
    with pytest.raises(ValueError):await plugin.act(params,ctx)
    assert calls==[] and rows==[]


@pytest.mark.asyncio
async def test_expired_or_reset_observation_never_starts_inference():
    plugin,params,ctx,rows,calls,*_=await fixture()
    plugin.clock=lambda:plugin.current.deadline
    with pytest.raises(ValueError,match="expired"):await plugin.act(params,ctx)
    assert calls==[] and rows==[]
    plugin.clock=lambda:0
    await plugin.executor.reset("other")
    with pytest.raises(ValueError,match="reset"):await plugin.act(params,ctx)
    assert calls==[] and rows==[]


@pytest.mark.asyncio
async def test_cancel_during_inference_stops_and_never_executes_late_reply():
    plugin,params,ctx,rows,calls,records,obs=await fixture()
    started,release=threading.Event(),threading.Event()
    def slow(_):
        started.set()
        release.wait(3)
        return np.zeros((50,14)),.1
    plugin.policy.infer=slow
    task=asyncio.create_task(plugin.act(params,ctx))
    await asyncio.to_thread(started.wait,1)
    with pytest.raises(RuntimeError,match="replace"):plugin.observe(obs)
    with pytest.raises(RuntimeError,match="active"):await plugin.act(params,ctx)
    ctx.cancelled.set()
    release.set()
    with pytest.raises(RuntimeError,match="cancelled"):await task
    assert rows==[] and records.proposals==[]
    assert records.events[-1]["payload"]["stop_ack"]["stopped"]


@pytest.mark.asyncio
async def test_quiesce_settles_archive_writes_before_late_policy_reply():
    plugin,params,ctx,rows,calls,records,_=await fixture()
    started,release=threading.Event(),threading.Event()
    def slow(_):
        started.set()
        release.wait(3)
        return np.zeros((50,14)),.1
    plugin.policy.infer=slow
    task=asyncio.create_task(plugin.act(params,ctx))
    try:
        assert await asyncio.to_thread(started.wait,1)
        ack=await plugin.quiesce()
        assert ack.acknowledged and task.done() and not plugin.active
        assert records.events[-1]["event_type"]=="native_intent_error"
        count=len(records.events)
    finally:
        release.set()
        await asyncio.gather(task,return_exceptions=True)
    await asyncio.sleep(.02)
    assert len(records.events)==count and rows==[] and records.proposals==[]
