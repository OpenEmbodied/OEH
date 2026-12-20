"""Runtime adapter serializes perception-only settings without changing legacy input."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from oeh_policy.configuration import validate_stmem
from oeh_policy.stmem_runtime import SpatialWorkerClient


@pytest.mark.asyncio
async def test_actual_worker_json_is_allowlisted_and_memory_is_separate(tmp_path, monkeypatch):
    calibration = tmp_path / 'calibration.json'
    calibration.write_text(json.dumps({'cam_head': {'frame_id': 'world', 'convention': 'opencv',
                                                  'units': 'm', 'source': 'observation'}}))
    cfg = {'stmem': {'python': '/python', 'da3_checkpoint': '/da3', 'sam3_checkpoint': '/sam3',
                    'calibration_file': str(calibration), 'labels': ['block'],
                    'observation_confidence_threshold': .75, 'context_max_entities': 3,
                    'api_key_file': '/private/key', 'custom_extension': {'enabled': False}},
           'review': {'teacher': {'api': 'codex_app_server'}, 'call_seconds': 90,
                      'first_call_extra_seconds': 0, 'hold_reserve_s': 12}}
    cfg['stmem'] = validate_stmem(cfg)
    original = copy.deepcopy(cfg)
    runtime = SimpleNamespace(cfg=cfg, output=tmp_path, emit=lambda *args: None)
    service = SpatialWorkerClient(runtime)
    fake = SimpleNamespace(stdout=SimpleNamespace(readline=AsyncMock(return_value=b'{"ready": true}\n')))
    start = AsyncMock(return_value=fake)
    monkeypatch.setattr('oeh_policy.stmem_runtime.asyncio.create_subprocess_exec', start)
    try:
        await service.start()
        payload = json.loads((tmp_path / 'stmem' / 'worker.json').read_text())
        assert payload == {'da3_checkpoint': '/da3', 'sam3_checkpoint': '/sam3',
                           'labels': ['block'], 'perception_seconds': 20., 'device': 'cuda',
                           'perception_policy': 'foundation-models', 'max_objects': 24,
                           'perception_every': 1}
        assert service.configuration.for_owner('memory') == {'observation_confidence_threshold': .75}
        assert service.configuration.for_owner('context') == {'context_max_entities': 3,
                                                             'context_max_chars': 24000, 'max_query_calls': 4}
        assert service.configuration.diagnostics()['custom_extension']['owner'] == 'unowned'
        assert start.call_args.args[0] == '/python'
        service.cfg['labels'].append('local-change')
        assert cfg == original
        assert service.configuration.worker_settings()['labels'] == ['block']
    finally:
        if service.stderr is not None:
            service.stderr.close()
