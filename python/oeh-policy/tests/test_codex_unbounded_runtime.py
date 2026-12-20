"""Unbounded Codex reaches the actual kernel bundle/SDK wiring and retains lifecycle guards."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy import runtime as module
from oeh_policy.runtime import Runtime, ReviewState
from oeh_sdk import Client, RpcError, protocol


@pytest.mark.asyncio
@pytest.mark.parametrize('timeout,expected_kernel,expected_sdk',[(None,0,None),(150,1800000,1800)])
async def test_actual_start_wires_kernel_zero_and_existing_sdk_none(tmp_path,monkeypatch,timeout,expected_kernel,expected_sdk):
    output=tmp_path/'attempt';output.mkdir()
    runtime=Runtime.__new__(Runtime)
    runtime.stmem=None;runtime.review=ReviewState();runtime.teacher_channel='python'
    runtime.teacher_model_client=SimpleNamespace(preflight=lambda:{'model':'fixture'})
    runtime.teacher_start=None;runtime.teacher_bridge=None
    runtime.cfg={'mode':'review','decision_seconds':5,'review':{'turn_seconds':1800,
        'teacher':{'api':'codex_app_server','request_timeout_s':timeout,'max_attempts':1}},'kernel':'unused'}
    runtime.output=output;runtime.contract=SimpleNamespace(benchmark='robodojo')
    runtime.backend=SimpleNamespace(reset=lambda:None);runtime.identity={};runtime.emit=lambda *a:None
    clients=[];rows=[]
    async def spawn(*args,**kwargs):
        nonlocal rows
        rows=json.loads((output/'bundles/policy.yaml').read_bytes())
        rpc=next(x for x in rows if x['id']=='rpc-server')
        Path(rpc['config']['uds']).touch()
        return SimpleNamespace(returncode=None)
    async def connect(socket,*,default_timeout):
        result=SimpleNamespace(default_timeout=default_timeout,on_notification=lambda *a:None,
                               call=AsyncMock(return_value={}))
        clients.append(result);return result
    monkeypatch.setattr(module.asyncio,'create_subprocess_exec',spawn)
    monkeypatch.setattr(module.Client,'connect_uds',connect)
    monkeypatch.setattr(module,'MotionPlugin',lambda _:SimpleNamespace(register=AsyncMock()))
    monkeypatch.setattr(module,'FastBrain',lambda _:SimpleNamespace(attach=AsyncMock()))
    import oeh_policy.teacher
    monkeypatch.setattr(oeh_policy.teacher,'TeacherBrain',lambda *a,**kw:SimpleNamespace(attach=AsyncMock()))
    try:
        await runtime.start()
        assert next(x for x in rows if x['id']=='brains')['config']['turn_timeout_ms']==expected_kernel
        assert runtime.teacher_client.default_timeout is expected_sdk or runtime.teacher_client.default_timeout==expected_sdk
        assert [c.default_timeout for c in clients[:3]]==[10,5,5]
        assert runtime.backend_connected
    finally:
        runtime.kernel_log.close();runtime.short_socket.cleanup()


def waiting_runtime(timeout,*,elapsed=9000,empty=True,failed=False):
    state=ReviewState();state.packet={'request_id':'request'}
    state.candidate=[] if empty else [[0]];state.holds=10;state.started=time.monotonic()-elapsed
    if failed:state.failed['request']='TeacherUnavailable'
    review={'teacher':{'api':'codex_app_server','request_timeout_s':timeout},
            'teacher_max_wait_s':900,'empty_candidate_holds':3,'call_seconds':.002,'hold_reserve_s':.001}
    runtime=SimpleNamespace(cfg={'review':review},review=state,executing=None,calls=0,replay=None,
        _review_fatal_check=lambda:None,_review_harness=AsyncMock(return_value=['hold']),
        get_action=AsyncMock(return_value=['new_request']),emit=lambda *a:None)
    return runtime


@pytest.mark.asyncio
async def test_null_does_not_give_up_or_abandon_request_while_llm_pending():
    runtime=waiting_runtime(None)
    assert await Runtime._review_get_action(runtime)==['hold']
    assert not runtime.review.failed and not runtime.review.finished
    assert runtime.review.packet['request_id']=='request'
    assert runtime._review_harness.await_args.args[0]=='hold'
    runtime.get_action.assert_not_awaited()


@pytest.mark.asyncio
async def test_finite_teacher_wait_and_empty_candidate_rules_are_unchanged():
    expired=waiting_runtime(150)
    await Runtime._review_get_action(expired)
    assert expired.review.failed=={'request':'teacher_max_wait_s'}
    assert expired._review_harness.await_args.args[0]=='fallback'
    empty=waiting_runtime(150,elapsed=0)
    assert await Runtime._review_get_action(empty)==['new_request']
    assert empty.review.finished=={'request':'abandoned'}


@pytest.mark.asyncio
async def test_null_does_not_ignore_real_failed_request():
    runtime=waiting_runtime(None,failed=True)
    await Runtime._review_get_action(runtime)
    assert runtime._review_harness.await_args.args[0]=='fallback'
    assert 'TeacherUnavailable' in runtime._review_harness.await_args.args[1]


@pytest.mark.asyncio
async def test_sdk_none_waits_without_deadline_but_disconnect_still_fails():
    accepted=asyncio.Event();release=asyncio.Event();peer=[]
    async def serve(reader,writer):
        peer.append(writer);await reader.readline();accepted.set();await release.wait()
        writer.close();await writer.wait_closed()
    server=await asyncio.start_server(serve,'127.0.0.1',0)
    reader,writer=await asyncio.open_connection(*server.sockets[0].getsockname())
    client=Client.from_streams(reader,writer,default_timeout=None)
    try:
        task=asyncio.create_task(client.call('fixture/wait'))
        await asyncio.wait_for(accepted.wait(),1)
        with pytest.raises(asyncio.TimeoutError):await asyncio.wait_for(asyncio.shield(task),.01)
        assert not task.done()
        release.set()
        with pytest.raises(RpcError) as caught:await asyncio.wait_for(task,1)
        assert caught.value.code==protocol.code.KERNEL_GONE
    finally:
        release.set();await client.close();server.close();await server.wait_closed()
