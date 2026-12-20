"""No episode wall deadline is distinct from native/action/decision/close guards."""
import asyncio,json
from types import SimpleNamespace
import pytest
from oeh_policy.contracts import validate_config,encoded
from oeh_policy.gateway import ExecutionGate
from oeh_policy.runtime import Runtime


def test_actual_runtime_null_wall_has_no_nonfinite_serialization(config,tmp_path):
    config['wall_seconds']=None;config['kernel']=str(tmp_path/'kernel');(tmp_path/'kernel').write_bytes(b'CPU identity fixture; not executed')
    assert validate_config(config)['wall_seconds']is None
    runtime=Runtime(config,object())
    assert runtime.gate.deadline is None and runtime.gate.native_step_limit==config['native_step_limit']
    assert runtime.gate.bound_deadline(123)==123
    assert runtime.gate.bound_deadline(None)is None
    assert 'Infinity'not in json.dumps(runtime.identity,allow_nan=False)
    assert b'null'in encoded(runtime.cfg)


@pytest.mark.parametrize('invalid',[0,-1,False,float('inf'),float('nan')])
def test_wall_invalid_not_mapped_to_unlimited(config,invalid):
    config['wall_seconds']=invalid
    with pytest.raises(ValueError,match='wall_seconds'):validate_config(config)


@pytest.mark.asyncio
async def test_null_episode_wall_keeps_receipts_and_native_cap(monkeypatch):
    events=[];gate=ExecutionGate(lambda *a:events.append(a),native_step_limit=1,deadline=None)
    ctx=SimpleNamespace(cancelled=asyncio.Event(),trace_id='trace',exec_id='exec');action={'joint':[0]}
    done=gate.offer([action],ctx,None)
    monkeypatch.setattr('oeh_policy.gateway.time.monotonic',lambda:1e12)
    ticket=gate.before(action);gate.after(ticket,action,terminal=False,observed_state_sha256='state')
    assert(await done)['executed_steps']==1
    with pytest.raises(ValueError,match='native action budget'):gate.offer([action],ctx,None)
    json.dumps(events,allow_nan=False)


@pytest.mark.asyncio
async def test_finite_decision_still_expires_without_episode_wall(monkeypatch):
    gate=ExecutionGate(lambda *a:None,native_step_limit=10,deadline=None);ctx=SimpleNamespace(cancelled=asyncio.Event(),trace_id='t',exec_id='e');done=gate.offer([{}],ctx,10)
    monkeypatch.setattr('oeh_policy.gateway.time.monotonic',lambda:20)
    with pytest.raises(RuntimeError,match='expired'):gate.before({})
    with pytest.raises(RuntimeError,match='expired'):await done


def test_other_benchmark_policy_cannot_opt_into_null_episode_wall(config):
    config.update(benchmark='libero',embodiment='single_arm_eef',wall_seconds=None)
    with pytest.raises(ValueError,match='only for RoboDojo'):validate_config(config)
