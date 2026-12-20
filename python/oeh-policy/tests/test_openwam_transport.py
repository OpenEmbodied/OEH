import json
import threading

import numpy as np
from PIL import Image
import pytest

from oeh_policy.openwam_protocol import (
    ProtocolPolicyClient, ProtocolError, SharedTransportError,
    array_to_wire, payload_from_wire, payload_to_wire,
)


def payload(image):
    return {'images': {'head': Image.fromarray(image)}, 'prompt': 'fixture', 'state': [1., 2.]}


@pytest.mark.parametrize('noise', [False, True])
def test_lossless_rgb_roundtrip_and_raw_fallback(noise):
    image = (np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
             if noise else np.full((96, 128, 3), 83, dtype=np.uint8))
    wire = payload_to_wire(payload(image))
    assert (wire['images']['head'].get('encoding') == 'png') is (not noise)
    assert np.array_equal(np.asarray(payload_from_wire(wire)['images']['head']), image)
    assert payload_from_wire(wire)['state'] == [1., 2.]
    if not noise:
        assert len(json.dumps(wire)) < len(json.dumps(array_to_wire(image))) / 10


def test_legacy_rgb_and_reject_misdeclared_png():
    image = np.zeros((16, 24, 3), dtype=np.uint8)
    old = {**payload(image), 'images': {'head': array_to_wire(image)}}
    assert np.array_equal(np.asarray(payload_from_wire(old)['images']['head']), image)
    wire = payload_to_wire(payload(image));wire['images']['head']['shape'][0] += 1
    with pytest.raises(ValueError, match='declared'):payload_from_wire(wire)


@pytest.mark.parametrize('fail_stage', [None, 'send', 'receive'])
def test_rpc_stage_bytes_id_and_no_replay(fail_stage):
    sent=[]
    class Connection:
        def send(self, raw):
            sent.append(json.loads(raw))
            if fail_stage == 'send':raise TimeoutError('blocked')
        def recv(self, timeout):
            if fail_stage == 'receive':raise TimeoutError('blocked')
            return json.dumps({'type': 'reset_ack', 'request_id':sent[-1]['request_id']})
    c=ProtocolPolicyClient.__new__(ProtocolPolicyClient)
    c._lock=threading.Lock();c._connection=Connection();c.timeout=.1
    c._timing={'calls':0,'generates':0,'gpu_ms':0.,'queue_ms':0.}
    if fail_stage:
        with pytest.raises(SharedTransportError):c.reset()
    else:c.reset()
    stats=c.take_timing()['transport'];assert len(sent)==len(stats)==1
    assert stats[0]['request_id']==sent[0]['request_id']
    assert stats[0]['stage']==(fail_stage or 'completed') and stats[0]['request_bytes']>0
    assert c.take_timing()['transport']==[]


def test_mismatched_rpc_id_is_rejected():
    class Connection:
        def send(self, raw):pass
        def recv(self, timeout):return '{"type":"reset_ack","request_id":"wrong"}'
    c=ProtocolPolicyClient.__new__(ProtocolPolicyClient)
    c._lock=threading.Lock();c._connection=Connection();c.timeout=.1
    with pytest.raises(ProtocolError,match='request id'):c.reset()


@pytest.mark.parametrize('advertised', [None, ['raw', 'png']])
def test_image_codec_negotiation_keeps_old_servers_compatible(advertised):
    from oeh_policy.openwam_protocol import XPolicyLabSessionClient
    c=XPolicyLabSessionClient.__new__(XPolicyLabSessionClient)
    c._image_encodings=None;c._lock=threading.Lock()
    c._timing={'calls':0,'generates':0,'gpu_ms':0.,'queue_ms':0.}
    messages=[]
    def ask(message):
        messages.append(message)
        if message['type']=='ping':
            return {'type':'pong',**({'rgb_encodings':advertised} if advertised else {})}
        return {'type':'actions','actions':array_to_wire(np.zeros((1,2,3),np.float32))}
    c._ask=ask
    image=np.zeros((24,24,3),np.uint8)
    for _ in range(2):
        result=c.generate_batch([payload(image)])
        assert result['actions'].shape==(1,2,3)
    assert [m['type'] for m in messages]==['ping','chunk','chunk']
    for message in messages[1:]:
        encoded=message['payloads'][0]['images']['head']
        assert (encoded.get('encoding')=='png') is bool(advertised)
        assert np.array_equal(np.asarray(payload_from_wire(message['payloads'][0])['images']['head']),image)


# -- the session lease held by the policy process (plan B, 2026-11-03) -----------------------------------------------

class FakeControl:
    """One instance's control port: ping reports its load; lease answers as the service does."""

    def __init__(self, name, open_sessions, max_sessions=4, refuse_first=None):
        self.name, self.open, self.max, self.refuse_first = name, open_sessions, max_sessions, refuse_first
        self.leased, self.released, self.connections = [], [], 0

    def connect(self, url, timeout):
        control, inst = self, self

        class Connection:
            def __enter__(self):
                control.connections += 1
                return self
            def __exit__(self, *exc):
                self.close()
            def send(self, raw):
                self.last = json.loads(raw)
            def recv(self, timeout=None):
                m = self.last
                if m['type'] == 'ping':
                    return json.dumps({'type': 'pong', 'identity_sha256': 'id-' + inst.name, 'service_id': inst.name,
                                       'sessions': {'open': inst.open, 'max': inst.max}})
                if m['type'] == 'lease':
                    if inst.refuse_first and m['attempt'] == inst.refuse_first:
                        return json.dumps({'type': 'error', 'code': 'session_open', 'message': 'already leased'})
                    inst.leased.append(m['attempt'])
                    return json.dumps({'type': 'lease_ack', 'session': m['attempt'], 'port': 9000 + len(inst.leased),
                                       'identity_sha256': 'id-' + inst.name, 'service_id': inst.name,
                                       'open_sessions': inst.open + 1})
                if m['type'] == 'release':
                    inst.released.append(1)
                    return json.dumps({'type': 'release_ack', 'generates': 3, 'queue_ms_total': 1.0})
                raise AssertionError(m)
            def close(self):
                pass
        return Connection()


def pool(tmp_path, instances):
    root = tmp_path / 'pool'
    root.mkdir()
    for inst in instances:
        (root / f'{inst.name}.json').write_text(json.dumps({
            'schema': 'oeh.shared_openwam.manifest.v1', 'identity': {'flavor': 'xpolicylab'},
            'identity_sha256': 'id-' + inst.name,
            'service': {'host': '127.0.0.1', 'control_port': 20000, 'service_id': inst.name}}))
    by_url = {inst.name: inst for inst in instances}
    def connect(url, timeout):
        # every fake control port is the same url; route by the manifest the lease is reading (its service id)
        return connect.current.connect(url, timeout)
    connect.current = None
    return root, by_url, connect


def test_the_lease_picks_the_least_loaded_instance_records_and_recovers_on_the_same_instance_first(tmp_path):
    from oeh_policy.openwam_protocol import SessionLease, read_manifest
    busy, idle = FakeControl('a-gpu4-0', 3), FakeControl('b-gpu4-1', 1)
    root, by_id, connect = pool(tmp_path, [busy, idle])
    original = SessionLease.ping
    def ping(self, manifest):
        connect.current = by_id[manifest['service']['service_id']]
        return original(self, manifest)
    acquire_one = SessionLease._acquire
    def acquire(self, path):
        connect.current = by_id[read_manifest(path)['service']['service_id']]
        return acquire_one(self, path)
    SessionLease.ping, SessionLease._acquire = ping, acquire
    try:
        lease = SessionLease(root, 'attempt-7', record_dir=tmp_path / 'attempt', connect=connect)
        lease.acquire()
        assert idle.leased == ['attempt-7'] and busy.leased == [] and lease.address == 'ws://127.0.0.1:9001'
        record = json.loads((tmp_path / 'attempt/openwam-session.json').read_text()) if lease.write_record() else None
        assert record['lease']['session'] == 'attempt-7' and record['holder'] == 'policy_process'
        assert record['service']['service_id'] == 'b-gpu4-1' and record['recoveries'] == []
        # the tunnel dropped: the service released the session; recover leases the same instance first
        entry = lease.recover()
        assert entry['same_instance'] and idle.leased == ['attempt-7', 'attempt-7'] and lease.port == 9002
        record = json.loads((tmp_path / 'attempt/openwam-session.json').read_text())
        assert len(record['recoveries']) == 1 and record['recoveries'][0]['to']['port'] == 9002
        lease.release()
        assert idle.released == [1] and lease.released['generates'] == 3
        assert json.loads((tmp_path / 'attempt/openwam-session.json').read_text())['release']['generates'] == 3
    finally:
        SessionLease.ping, SessionLease._acquire = original, acquire_one


def test_a_half_open_session_is_re_leased_under_a_fresh_name_and_a_gone_instance_is_skipped(tmp_path):
    from oeh_policy.openwam_protocol import SessionLease, read_manifest
    stuck = FakeControl('a-gpu4-0', 0, refuse_first='attempt-7')
    root, by_id, connect = pool(tmp_path, [stuck])
    acquire_one = SessionLease._acquire
    def acquire(self, path):
        connect.current = by_id[read_manifest(path)['service']['service_id']]
        return acquire_one(self, path)
    SessionLease._acquire = acquire
    try:
        lease = SessionLease(root, 'attempt-7', connect=connect)
        lease.acquire()
        assert stuck.leased == ['attempt-7.k1'] and lease.ack['session'] == 'attempt-7.k1'
        (root / 'a-gpu4-0.json').unlink()  # the instance restarted: no manifest, nothing to lease
        with pytest.raises(ValueError, match='no manifest'):
            lease.recover()
    finally:
        SessionLease._acquire = acquire_one


def test_recover_session_reconnects_first_and_releases_only_when_the_session_is_gone():
    from oeh_policy.openwam_protocol import XPolicyLabSessionClient, remote_xpolicylab_model
    calls = []
    class Lease:
        address = 'ws://127.0.0.1:2'
        def recover(self):
            calls.append('recover'); return {'same_instance': True}
    class Remote:
        address = 'ws://127.0.0.1:1'
        def __init__(self, answers): self.answers = list(answers)
        def reconnect(self, address=None):
            calls.append(('reconnect', address))
            if address: self.address = address
        def _ckpt_contract(self):
            answer = self.answers.pop(0)
            if isinstance(answer, Exception): raise answer
            return answer
    model = remote_xpolicylab_model(object).__new__(remote_xpolicylab_model(object))
    model._lease = Lease()
    model._remote = Remote([{'flavor': 'xpolicylab'}])
    assert model.recover_session()['mode'] == 'reconnected' and calls == [('reconnect', None)]
    calls.clear()
    model._remote = Remote([ProtocolError('shared OpenWAM session: session_not_leased: no session is leased'),
                            {'flavor': 'xpolicylab'}])
    result = model.recover_session()
    assert result['mode'] == 'released' and calls == [('reconnect', None), 'recover', ('reconnect', 'ws://127.0.0.1:2')]
    calls.clear()
    model._remote = Remote([ProtocolError('shared OpenWAM session: bad_request: nonsense')])
    with pytest.raises(ProtocolError, match='bad_request'):
        model.recover_session()
    model._lease = None
    model._remote = Remote([SharedTransportError('reconnect failed')])
    with pytest.raises(SharedTransportError, match='no lease'):
        model.recover_session()
