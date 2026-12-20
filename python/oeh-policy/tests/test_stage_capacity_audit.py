"""The read-only audit distinguishes capacity, usage, and delivery evidence."""
import importlib.util
import hashlib
from pathlib import Path

import pytest

from test_stage_reset_policy import setup, ready, control


_script = Path(__file__).resolve().parents[3] / 'experiments/weekly/2026-W43/062-stage-reset-implementation/audit_capacity.py'
_spec = importlib.util.spec_from_file_location('stage_capacity_audit', _script)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
audit = _module.audit


@pytest.mark.asyncio
async def test_audit_actual_teacher_reset_is_read_only_and_separates_usage(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    c, cid = await ready(brain, p)
    await c.dispatch_actions(brain, control(p), p, cid, {'count': 0}, 4)
    await brain._call(p)
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    report = audit(tmp_path)
    assert report['journal_integrity_verified'] and not report['deployment_ready']
    assert report['provider_usage_complete']
    assert report['provider_usage_totals']['input_tokens'] == 300
    assert len(report['seeds']) == 1 and report['seeds'][0]['delivery_confirmed']
    assert report['seeds'][0]['capacity_estimate']['estimated_input'] > 300
    assert report['issues'] == []
    assert before == {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}


@pytest.mark.asyncio
async def test_base_or_unexercised_seed_is_not_synthesized(tmp_path):
    with pytest.raises(ValueError, match='unavailable'):
        audit(tmp_path)
    runtime, p, client, brain = setup(tmp_path)
    await brain._call(p)
    report = audit(tmp_path)
    assert report['seeds'] == []
    assert {'reason': 'reset_seed_not_exercised'} in report['issues']


@pytest.mark.asyncio
async def test_unknown_submission_does_not_become_zero_usage_or_confirmed(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    await brain._call(p)
    c = brain.context_controller
    c.stage_log('model_submitted', {'submission_id': 'unknown', 'seed_hash': None}, p)
    report = audit(tmp_path)
    assert not report['provider_usage_complete'] and report['provider_usage_totals'] is None
    assert report['calls'][-1]['provider_usage'] is None
    assert report['calls'][-1]['capacity_estimate'] is None
    assert not report['calls'][-1]['delivery_confirmed']


@pytest.mark.asyncio
async def test_changed_source_and_mismatched_submission_are_rejected(tmp_path):
    runtime, p, client, brain = setup(tmp_path)
    await brain._call(p)
    c = brain.context_controller
    c.stage_log('model_output', {'submission': {'sequence': 0, 'submission_id': 'wrong'}}, p)
    with pytest.raises(ValueError, match='preceding submission'):
        audit(tmp_path)
    source = tmp_path / 'teacher/call-0001.json'
    source.write_text('{}')
    with pytest.raises(ValueError, match='source checksum'):
        audit(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize('kind,field,value,reason', [
    ('delivery_confirmed', 'thread_id', 'different-thread', 'provider thread'),
    ('model_output', 'response_id', 'different-response', 'identity/usage mismatch'),
    ('model_output', 'usage', {'input_tokens': 1, 'output_tokens': 1}, 'identity/usage mismatch'),
])
async def test_journal_claims_must_match_archived_provider_output(tmp_path, kind, field, value, reason):
    runtime, p, client, brain = setup(tmp_path)
    await brain._call(p)
    c = brain.context_controller
    # Produce a hash-valid but semantically inconsistent journal: checksums alone
    # cannot prove the confirmation actually describes the archived provider reply.
    from oeh_policy.context.interaction_records import encoded
    rows = [dict(row) for row in c.stage_records.rows]
    confirmation = next(row for row in rows if row['kind'] == kind)
    payload = c.stage_records.payload(confirmation)
    payload[field] = value
    raw = encoded(payload)
    digest = hashlib.sha256(raw).hexdigest()
    (c.stage_records.directory / (digest + '.json')).write_bytes(raw)
    confirmation.update(payload_ref=digest + '.json', payload_sha256=digest)
    c.stage_records.path.write_bytes(b''.join(encoded(row) + b'\n' for row in rows))
    with pytest.raises(ValueError, match=reason):
        audit(tmp_path)


@pytest.mark.asyncio
async def test_audit_rejects_journal_appended_after_snapshot(tmp_path, monkeypatch):
    runtime, p, client, brain = setup(tmp_path)
    await brain._call(p)
    c = brain.context_controller
    from oeh_policy.context.interaction_records import InteractionRecords
    original_read = InteractionRecords.read

    def concurrent_append(records, *args, **kwargs):
        snapshot = original_read(records, *args, **kwargs)
        c.stage_log('model_submitted', {'submission_id': 'concurrently-submitted', 'seed_hash': None}, p)
        return snapshot

    monkeypatch.setattr(InteractionRecords, 'read', concurrent_append)
    with pytest.raises(ValueError, match='journal changed during audit'):
        audit(tmp_path)
