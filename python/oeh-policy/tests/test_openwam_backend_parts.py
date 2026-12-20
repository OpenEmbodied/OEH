"""Module C1 (plugin/l2-backend-openwam-serving): OpenWAM's serving, shared session and protocol belong to the row
backend.openwam (service policy.backend), and the runtime-config entry names are the backend row's declarations.

The row's Provider module oeh_policy.backends.openwam declares REPORT_ENTRY (the entry of the report the policy server writes
through it), SERVING (per `compute.serving.mode`, the entry of that mode's report) and PARTS (the modules beyond its own that
implement it: oeh_policy.openwam_protocol, oeh_eval.serving, oeh_eval.shared_openwam; their files stay where they are).
oeh_policy.model reports every row, class rows too, under getattr(row module, "REPORT_ENTRY", "openwam_model"). oeh_eval
imports nothing of oeh_policy at module level, so oeh_eval.runtime_config spells the same names; this file holds the two
spellings equal, pins the report bytes, and lists every module that still imports a part directly.
"""
import ast
import copy
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest

from oeh_eval import runtime_config, serving
from oeh_policy import backends, plugins
from oeh_policy.backends import classes, openwam
from oeh_policy.contracts import digest, validate_config
from oeh_policy.plugins import registry
from test_backend_plugins import StubClassBackend, stub_backend, stub_class_package

PYTHON = Path(__file__).resolve().parents[2]
PACKAGES = (PYTHON / 'oeh-policy', PYTHON / 'oeh-eval')
ROLES = {'protocol': 'oeh_policy.openwam_protocol', 'serving': 'oeh_eval.serving',
         'shared_service': 'oeh_eval.shared_openwam'}


def test_backend_openwam_declares_its_report_entry_its_serving_entries_and_its_parts():
    assert openwam.REPORT_ENTRY == 'openwam_model'
    assert openwam.SERVING == {'exclusive': 'openwam_server', 'shared': 'openwam_shared_session'}
    assert openwam.PARTS == ROLES
    for module in openwam.PARTS.values():
        assert importlib.util.find_spec(module) is not None, module
    # the modes are the evaluator's serving modes; `external` (a resident server outside OEH's serving) is not OpenWAM's
    assert set(openwam.SERVING) < set(serving.MODES) and 'external' not in openwam.SERVING
    # the row's manifest is unchanged: the declarations live in its module, the manifest names that module
    row = plugins.HOST.manifest('backend.openwam')
    assert (row.module, row.provide, row.kind, row.capabilities) == ('backends.openwam', ('policy.backend',), 'backend', None)


def test_the_evaluator_spells_the_rows_entries_as_the_row_declares_them():
    assert runtime_config.OPENWAM_MODEL_ENTRY == openwam.REPORT_ENTRY
    assert {'exclusive': runtime_config.OPENWAM_SERVER_ENTRY, 'shared': runtime_config.OPENWAM_SHARED_ENTRY} == openwam.SERVING
    assert inspect.signature(runtime_config.report_policy).parameters['entry'].default == openwam.REPORT_ENTRY
    assert classes.REPORT_ENTRY == 'model_backend_plugin'


def test_the_reports_keep_their_bytes(tmp_path, monkeypatch):
    """report_policy's default entry and report_policy_fatal's entry are backend.openwam's REPORT_ENTRY, byte for byte."""
    for key in ('OPENWAM_CKPT_DIR', 'OPENWAM_ROOT', 'OPENWAM_DEPLOY_CONFIG'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(tmp_path / 'events.jsonl'))
    runtime_config.report_policy({'ckpt_dir': '/c', 'seed': 0})
    runtime_config.report_policy_fatal('policy runtime failed to start: RuntimeError: kernel')
    assert (tmp_path / runtime_config.POLICY_FILE).read_text(encoding='utf-8') == (
        '{"constructor_args": {"ckpt_dir": "/c", "seed": 0}, "entry": "openwam_model", "environment": '
        '{"OPENWAM_CKPT_DIR": null, "OPENWAM_DEPLOY_CONFIG": null, "OPENWAM_ROOT": null}, '
        '"schema": "oeh.eval.runtime_config.v1"}')
    assert (tmp_path / runtime_config.FATAL_FILE).read_text(encoding='utf-8') == (
        '{"entry": "openwam_model", "reason": "policy runtime failed to start: RuntimeError: kernel", '
        '"schema": "oeh.eval.runtime_config.v1"}')


@pytest.mark.parametrize('declared, expected', [(None, 'openwam_model'), ('custom_backend_model', 'custom_backend_model')])
def test_the_policy_server_reports_a_module_row_under_its_report_entry(config, tmp_path, monkeypatch, declared, expected):
    from oeh_policy.model import Model
    stub_backend(monkeypatch)
    if declared is not None:
        monkeypatch.setattr(sys.modules['oeh_backend_stub'], 'REPORT_ENTRY', declared, raising=False)
    reported = _report(Model, config, tmp_path, monkeypatch, 'stub')
    assert (reported['entry'], reported['constructor_args']) == (expected, {'backend': 'stub', 'url': 'ws://x'})


def test_the_policy_server_reports_a_class_row_under_the_class_rows_report_entry(config, tmp_path, monkeypatch):
    from oeh_policy.model import Model
    stub_class_package(monkeypatch)
    StubClassBackend.instances.clear()
    reported = _report(Model, config, tmp_path, monkeypatch, 'stubclass')
    assert (reported['entry'], reported['constructor_args']) == (classes.REPORT_ENTRY, {'backend': 'stubclass', 'url': 'ws://x'})
    # the class row's entry comes from its row module now: a class row module with another REPORT_ENTRY reports that one
    monkeypatch.setattr(classes, 'REPORT_ENTRY', 'another_entry')
    assert _report(Model, config, tmp_path / 'again', monkeypatch, 'stubclass')['entry'] == 'another_entry'


def _report(Model, config, tmp_path, monkeypatch, plugin):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': plugin, 'url': 'ws://x'}}))
    sidecar = tmp_path / 'events.jsonl'
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.setenv('ROBODOJO_RUN_ID', 'synthetic-backend')
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(sidecar))
    model = Model({'action_type': 'ee'})
    model.close_episode()
    return json.loads((sidecar.parent / runtime_config.POLICY_FILE).read_text(encoding='utf-8'))


def test_model_py_reports_every_row_through_one_call_with_the_rows_entry():
    """The class branch no longer spells its entry: one report_policy call, the entry the selected row's module declares."""
    source = (PYTHON / 'oeh-policy' / 'oeh_policy' / 'model.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'report_policy']
    assert len(calls) == 1
    entry = {keyword.arg: keyword.value for keyword in calls[0].keywords}['entry']
    assert ast.unparse(entry) == "getattr(self.backend_module, 'REPORT_ENTRY', 'openwam_model')"
    literals = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    assert 'model_backend_plugin' not in literals


def test_the_host_serves_backend_openwam_with_its_parts_and_disposes_to_nothing(config):
    """G6/G7: the default configuration (no backend block) and the row written as a plugin row both select backend.openwam;
    the host's policy.backend is the module that declares the parts; the activation disposes to nothing; reloading the frozen
    composition changes nothing (G3)."""
    default = validate_config(copy.deepcopy(config))
    assert 'backend' not in default and backends.select(default) is openwam
    composed = validate_config({**copy.deepcopy(config), 'plugins': {'rows': [{'id': 'backend.openwam'}]}})
    assert composed['backend'] == {'plugin': 'openwam'} and composed['plugins']['composed'][0] == 'backend.openwam'
    assert digest(validate_config(json.loads(json.dumps(composed)))) == digest(composed)
    for cfg in (default, composed):
        activation = plugins.activate(cfg)
        try:
            assert plugins.service(cfg, 'policy.backend') is openwam
            assert activation.registrations()['services']['policy.backend'] == ['backend.openwam']
            assert plugins.service(cfg, 'policy.backend').PARTS == ROLES
        finally:
            activation.dispose()
        assert activation.registrations()['services'] == {} and plugins.HOST.activations() == ()


# Every module (both packages, function-level imports too) that imports a part of backend.openwam other than the row module
# and the parts themselves, with why it still does and the lane that removes it. A new direct import fails here.
ALLOWED_IMPORTERS = {
    'oeh_policy.openwam_protocol': {
        'oeh_policy.backends.openwam': 'the row itself',
        'oeh_eval.shared_openwam': 'a part: the shared service speaks the protocol',
        'oeh_policy.runtime': 'SharedTransportError, imported inside two runtime.py functions; runtime.py is frozen until lane G',
        'oeh_policy.libero_server': 'bench.libero policy half (ProtocolPolicyClient); lane B, bench.libero',
        'oeh_eval.robodojo_launch': 'bench.robodojo launcher (lease env names); lane B, bench.robodojo',
    },
    'oeh_eval.shared_openwam': {
        'oeh_eval.openwam_load': "the shared service's latency probe, a tool command (W1: backend.openwam tool)",
    },
    'oeh_eval.serving': {
        # evaluator host: the campaign seals the session record and counts its serving events by role (C3), the matrix
        # checks a condition's serving block, the CLI and the study start services
        'oeh_eval.campaign': 'evaluator host', 'oeh_eval.matrix': 'evaluator host', 'oeh_eval.cli': 'evaluator host',
        'oeh_eval.study': 'evaluator host',
        # bench.adapter Providers and their launchers lease sessions or start servers by serving mode; lane B per benchmark
        'oeh_eval.bench_common.launch': 'lane B', 'oeh_eval.robodojo': 'lane B', 'oeh_eval.robodojo_launch': 'lane B',
        'oeh_eval.libero': 'lane B', 'oeh_eval.libero_launch': 'lane B', 'oeh_eval.robotwin': 'lane B',
        'oeh_eval.robotwin_launch': 'lane B', 'oeh_eval.robocasa365': 'lane B', 'oeh_eval.robocasa365_launch': 'lane B',
        'oeh_eval.robocasa_gr1': 'lane B', 'oeh_eval.robocasa_gr1_launch': 'lane B', 'oeh_eval.vlabench': 'lane B',
        'oeh_eval.vlabench_launch': 'lane B', 'oeh_eval.ebench': 'lane B', 'oeh_eval.ebench_launch': 'lane B',
    },
}


def _module_name(path, root):
    parts = list(path.relative_to(root).with_suffix('').parts)
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def importers():
    """{part: {importing module}} over python/oeh-policy and python/oeh-eval (tests left out), any import statement."""
    found = {part: set() for part in ROLES.values()}
    for root in PACKAGES:
        for path in sorted(root.rglob('*.py')):
            if 'tests' in path.relative_to(root).parts:
                continue
            name = _module_name(path, root)
            package = name if path.name == '__init__.py' else name.rpartition('.')[0]
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.ImportFrom):
                    base = node.module or ''
                    if node.level:
                        up = package.split('.')[:len(package.split('.')) - (node.level - 1)]
                        base = '.'.join(up + ([node.module] if node.module else []))
                    targets = {base} | {f'{base}.{alias.name}' for alias in node.names}
                elif isinstance(node, ast.Import):
                    targets = {alias.name for alias in node.names}
                else:
                    continue
                for part in found:
                    if part in targets and name != part:
                        found[part].add(name)
    return found


def test_the_parts_are_imported_only_by_the_row_its_parts_and_the_listed_consumers():
    found = importers()
    assert {part: sorted(names) for part, names in found.items()} == \
        {part: sorted(allowed) for part, allowed in ALLOWED_IMPORTERS.items()}
    # no policy host file reaches a part: the policy server, the gateway and the contracts go through the backend row
    for host in ('oeh_policy.model', 'oeh_policy.deploy', 'oeh_policy.contracts', 'oeh_policy.cli', 'oeh_policy.teacher'):
        assert all(host not in names for names in found.values()), host
