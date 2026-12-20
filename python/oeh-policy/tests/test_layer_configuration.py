"""Legacy configuration compatibility without cross-layer mutation."""
import copy
import json
from pathlib import Path

import pytest

from oeh_policy.configuration import validate_stmem
from oeh_policy.contracts import validate_config
from oeh_policy.context.config import base_teacher_settings


def stmem_settings():
    return {**{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint', 'calibration_file')},
            'labels': ['block']}


@pytest.mark.parametrize('valid', [False, True])
def test_cross_layer_validation_never_changes_caller_on_success_or_failure(valid):
    cfg = {'stmem': stmem_settings(), 'review': {'teacher': {'api': 'codex_app_server', 'context_reset_every': 7},
           'call_seconds': 90 if valid else 110, 'first_call_extra_seconds': 0, 'hold_reserve_s': 12}}
    original = copy.deepcopy(cfg)
    if valid:
        assert validate_stmem(cfg)['perception_seconds'] == 20.
    else:
        with pytest.raises(ValueError, match='120'):
            validate_stmem(cfg)
    assert cfg == original


def test_base_configuration_is_context_owned_and_copy_isolated():
    given = {'context_reset_every': 7, 'input_context': {'enforce_budget': False}}
    normalized = base_teacher_settings(given)
    assert normalized['context_reset_every'] == 0
    normalized['input_context']['enforce_budget'] = True
    assert given == {'context_reset_every': 7, 'input_context': {'enforce_budget': False}}


@pytest.mark.parametrize('memory_enabled', [False, True])
def test_application_parser_preserves_legacy_reset_only_outside_memory_base(config, memory_enabled):
    template = json.loads((Path(__file__).parents[1] / 'examples/openwam-review.template.json').read_text())
    config.update(mode='review-stmem' if memory_enabled else 'review', review=template['review'])
    config['review']['teacher']['context_reset_every'] = 7
    if memory_enabled:
        config['stmem'] = stmem_settings()
    original = copy.deepcopy(config)
    normalized = validate_config(config)
    assert normalized['review']['teacher']['context_reset_every'] == (0 if memory_enabled else 7)
    assert config == original


def test_stmem_projection_preserves_canonical_identity_and_nested_isolation():
    from oeh_policy.configuration import StmemConfiguration
    from oeh_policy.contracts import digest
    cfg = {'stmem': stmem_settings(), 'review': {'teacher': {'api': 'codex_app_server'},
           'call_seconds': 90, 'first_call_extra_seconds': 0, 'hold_reserve_s': 12}}
    normalized = validate_stmem(cfg)
    before, identity = copy.deepcopy(normalized), digest(normalized)
    layers = StmemConfiguration(normalized)
    perception = layers.for_owner('perception')
    perception['labels'].append('other')
    worker = layers.worker_settings()
    worker['labels'].append('another')
    assert layers.for_owner('perception')['labels'] == ['block']
    assert normalized == before and digest(normalized) == identity
    assert layers.for_owner('memory') == {'observation_confidence_threshold': .6}
    assert layers.for_owner('context') == {'max_query_calls': 4}
    assert layers.diagnostics()['max_query_calls'] == {'source': 'stmem.max_query_calls', 'owner': 'context'}
    diagnostics = layers.diagnostics()
    diagnostics['max_query_calls']['owner'] = 'perception'
    assert layers.diagnostics()['max_query_calls']['owner'] == 'context'


def test_worker_projection_allowlist_and_unknown_registration():
    from oeh_policy.configuration import StmemConfiguration
    value = {**stmem_settings(), 'camera': 'cam_head', 'startup_seconds': 60,
             'max_query_calls': 4, 'context_max_entities': 6, 'context_max_chars': 24000,
             'observation_confidence_threshold': .6, 'task_protocol': 'press_by_number-public-v1',
             'api_key_file': '/private/key', 'model': 'not-a-perception-model',
             'extension': {'nested': [1]}, 'semantic': {'api_key_file': '/private/helper'}}
    before = copy.deepcopy(value)
    layers = StmemConfiguration(value)
    assert layers.worker_settings() == {'da3_checkpoint': '/fixture', 'sam3_checkpoint': '/fixture', 'labels': ['block']}
    assert layers.for_owner('execution') == {'task_protocol': 'press_by_number-public-v1'}
    assert layers.diagnostics()['extension']['owner'] == 'unowned'
    assert layers.diagnostics()['api_key_file']['owner'] == 'unowned'
    assert layers.diagnostics()['semantic']['owner'] == 'retired'
    assert '/private' not in json.dumps(layers.diagnostics())
    assert value == before


@pytest.mark.parametrize('extra', [{}, {'max_edge': None, 'mask_threshold': 0},
                                    {'max_edge': 504, 'mask_threshold': .5, 'device': 'cuda'}])
def test_worker_projection_keeps_shared_inference_signature(extra):
    from oeh_policy.configuration import StmemConfiguration
    from oeh_policy.perception.stmem_inference import identity
    value = {**stmem_settings(), **extra}
    worker = StmemConfiguration(value).worker_settings()
    assert identity(worker) == identity(value)
    for key in ('max_edge', 'mask_threshold', 'device'):
        assert (key in worker) == (key in value)


def test_context_projection_for_lightweight_runtime_does_not_share_config():
    from types import SimpleNamespace
    from oeh_policy.context.config import stmem_settings as context_settings
    runtime = SimpleNamespace(cfg={'stmem': {'max_query_calls': 4, 'context_max_entities': 2,
                                           'api_key_file': '/private/key'}})
    projected = context_settings(runtime)
    assert projected == {'max_query_calls': 4, 'context_max_entities': 2}
    projected['max_query_calls'] = 99
    assert context_settings(runtime)['max_query_calls'] == 4


def test_legacy_helper_retirement_and_extension_values_stay_canonical():
    from oeh_policy.configuration import StmemConfiguration
    cfg = {'stmem': {**stmem_settings(), 'semantic': {'model': 'retired'},
                    'discover_every': 7, 'extension': {'enabled': False, 'limit': 0, 'optional': None}},
           'review': {'teacher': {'api': 'codex_app_server'}, 'call_seconds': 90,
                      'first_call_extra_seconds': 0, 'hold_reserve_s': 12}}
    original = copy.deepcopy(cfg)
    normalized = validate_stmem(cfg)
    layers = StmemConfiguration(normalized)
    assert 'semantic' not in normalized and 'discover_every' not in normalized
    assert normalized['extension'] == {'enabled': False, 'limit': 0, 'optional': None}
    assert layers.diagnostics()['extension'] == {'source': 'stmem.extension', 'owner': 'unowned'}
    assert 'extension' not in layers.worker_settings()
    assert cfg == original
