"""Module C2: the policy gateway's per-step head image is decided by one rule in the Service Definition,
oeh_policy.backends.per_step_head_frame, which oeh_policy.deploy only asks.

The rule (coordinator ruling 2026-11-12): OEH_ACK_HEAD_FRAME == "1" first, else the selected backend row's declared
capability per_step_head_frame, else False. Every combination of the launch switch's value and the row's declaration
acknowledges as the gateway did before the rule moved (trunk 4884a1e29, deploy.py:102 and backend_head_frame), which
`trunk()` below copies as the oracle. The capability decides whenever the launch does not set the switch.
"""
import ast
from pathlib import Path

import json
import pytest

import oeh_policy
from oeh_policy import backends
from oeh_policy.backends import HEAD_FRAME_ENV, HEAD_FRAME_ON, per_step_head_frame
from oeh_policy.deploy import NativeGateway, backend_head_frame
from oeh_policy.plugins import registry
from test_backend_plugins import stub_backend, stub_class_package
from test_class_row_capabilities import DECLARED, clean_registry, wallx  # noqa: F401 (fixtures)
from test_deploy import Client, Env, Log

# The switch's values: unset, the one value read as "on", and values a launch could plausibly write that never were.
SWITCH = [None, '1', '0', '', 'true', 'True', 'yes', 'on', ' 1', '1 ', '01', 'false']
# Every kind of selected row: no frozen configuration; backend.openwam (no `backend` block, and named); a module row and a
# class row declaring True and False; a class row declaring none (a discovered package) and the real WallX package.
ROWS = ['no-config', 'openwam', 'openwam-named', 'module-true', 'module-false', 'class-true', 'class-false',
        'class-undeclared', 'wallx']
# What each row declares for per_step_head_frame (None: no capabilities).
DECLARES = {'no-config': None, 'openwam': False, 'openwam-named': False, 'module-true': True, 'module-false': False,
            'class-true': True, 'class-false': False, 'class-undeclared': None, 'wallx': None}


def trunk(environ, cfg):
    """The gateway's decision before C2, copied from trunk 4884a1e29: `os.environ.get("OEH_ACK_HEAD_FRAME") == "1" or
    backend_head_frame()`, where backend_head_frame was False without a frozen configuration or a `backend` block."""
    if environ.get('OEH_ACK_HEAD_FRAME') == '1':
        return True
    if not cfg or not cfg.get('backend'):
        return False
    declared = backends.capabilities(cfg)
    return bool(declared and declared['per_step_head_frame'])


@pytest.fixture
def row(request, config, monkeypatch, clean_registry, wallx):  # noqa: F811
    """The frozen configuration selecting the row `request.param`, with the registry as that row needs it."""
    kind = request.param
    if kind == 'no-config':
        return None
    if kind == 'openwam':
        return config
    if kind == 'openwam-named':
        return {**config, 'backend': {'plugin': 'openwam'}}
    if kind.startswith('module-'):
        stub_backend(monkeypatch, head_frame=kind == 'module-true')
        return {**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}}
    if kind in ('class-true', 'class-false'):
        stub_class_package(monkeypatch)
        declared = {**DECLARED, 'per_step_head_frame': kind == 'class-true'}
        monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (registry.class_row('stubclass', capabilities=declared),))
        return {**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}}
    if kind == 'class-undeclared':
        stub_class_package(monkeypatch)
        return {**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}}
    assert kind == 'wallx'
    return {**config, 'backend': wallx}


def environment(switch, extra=None):
    environ = dict(extra or {})
    if switch is not None:
        environ[HEAD_FRAME_ENV] = switch
    return environ


@pytest.mark.parametrize('switch', SWITCH)
@pytest.mark.parametrize('row', ROWS, indirect=True)
def test_every_switch_value_and_row_decides_as_the_trunk_gateway_did(row, switch, request):
    kind = request.node.callspec.params['row']
    environ = environment(switch)
    if row is not None:
        assert (backends.capabilities(row) or {}).get('per_step_head_frame') == DECLARES[kind]
    expected = switch == '1' or DECLARES[kind] is True
    assert per_step_head_frame(row, environ) is expected
    assert per_step_head_frame(lambda: row, environ) is expected
    assert trunk(environ, row) is expected


@pytest.mark.parametrize('switch', SWITCH)
@pytest.mark.parametrize('row', ROWS, indirect=True)
def test_the_gateway_reads_the_frozen_configuration_the_attempt_names(row, switch, tmp_path, request):
    named = {}
    if row is not None:
        frozen = tmp_path / 'frozen.json'
        frozen.write_text(json.dumps(row))
        named = {'OEH_EVAL_INTERNAL_CONFIG': json.dumps({'policy_config': str(frozen)})}
    environ = environment(switch, named)
    assert backend_head_frame(environ) is trunk(environ, row)
    # OEH_POLICY_CONFIG names it as well (the policy server's other spelling).
    if row is not None:
        environ = environment(switch, {'OEH_POLICY_CONFIG': str(tmp_path / 'frozen.json')})
        assert backend_head_frame(environ) is trunk(environ, row)


@pytest.mark.parametrize('switch', [None, '1', '0'])
@pytest.mark.parametrize('row', ['openwam', 'module-true', 'class-false', 'wallx'], indirect=True)
def test_the_acknowledgement_carries_the_head_image_exactly_when_the_rule_says(row, switch, tmp_path, monkeypatch,
                                                                             observation):
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(row))
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.delenv('OEH_POLICY_CONFIG', raising=False)
    if switch is None:
        monkeypatch.delenv(HEAD_FRAME_ENV, raising=False)
    else:
        monkeypatch.setenv(HEAD_FRAME_ENV, switch)
    client = Client({})
    gateway = NativeGateway(Env(observation), client, Log())
    gateway.take_action({})
    gateway.get_obs()
    name, payload = client.calls[-1]
    assert name == 'after_action'
    expected = trunk(environment(switch), row)
    assert gateway.head_frame is expected
    assert ('head_frame' in payload['obs']) is expected
    if expected:
        assert payload['obs']['head_frame'] is not None
        assert payload['obs']['head_frame'].tobytes() == observation['vision']['cam_head']['color'].tobytes()
    assert set(payload['obs']) - {'head_frame'} == {'ticket', 'action', 'state', 'terminal'}


def test_with_the_switch_on_no_configuration_is_read_as_before(tmp_path):
    # The trunk gateway short-circuited on the switch: a launch with it never read the frozen file there.
    missing = {'OEH_POLICY_CONFIG': str(tmp_path / 'missing.json')}
    assert backend_head_frame(environment(HEAD_FRAME_ON, missing)) is True
    with pytest.raises(FileNotFoundError):
        backend_head_frame(environment(None, missing))
    with pytest.raises(FileNotFoundError):
        backend_head_frame(environment('0', missing))
    assert per_step_head_frame(lambda: pytest.fail('read under the switch'), environment(HEAD_FRAME_ON)) is True


def test_only_the_service_definition_names_the_launch_switch():
    # The gateway asks oeh_policy.backends; no other oeh_policy module reads OEH_ACK_HEAD_FRAME (docstrings and comments
    # may mention it). The writer is the evaluator's compiler (oeh_eval.matrix_emit), outside this package.
    package = Path(oeh_policy.__file__).parent
    readers = sorted(str(path.relative_to(package)) for path in package.rglob('*.py')
                     if any(isinstance(node, ast.Constant) and node.value == 'OEH_ACK_HEAD_FRAME'
                            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))))
    assert readers == ['backends/__init__.py']
    assert (HEAD_FRAME_ENV, HEAD_FRAME_ON) == ('OEH_ACK_HEAD_FRAME', '1')
