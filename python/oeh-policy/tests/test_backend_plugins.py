"""The policy backend seam: OpenWAM is the default and unchanged; another backend is a plugin row; capabilities replace names."""
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from oeh_policy import backends, plugins
from oeh_policy.backends import CAPABILITY_KEYS, DEFAULT
from oeh_policy.contracts import validate_config
from oeh_policy.deploy import backend_head_frame
from oeh_policy.plugins import registry


def stub_backend(monkeypatch, name='stub', *, head_frame=True, caps=None):
    """A backend distribution, as an entry point would register it, with a recording model object."""
    module = ModuleType(f'oeh_backend_{name}')
    frames = []
    model = SimpleNamespace(resets=0, frames=frames, reset=lambda: None, update_obs=lambda obs: None, get_action=lambda: [],
                            record_frame=lambda frame, state=None: frames.append((frame, state)))
    module.enabled = lambda cfg: backends.selected_id(cfg) == f'backend.{name}'
    module.validate_config = lambda cfg: (_ for _ in ()).throw(ValueError('stub needs url')) \
        if module.enabled(cfg) and not cfg['backend'].get('url') else None
    module.official_arguments = lambda cfg, model_cfg: {'backend': name, 'url': cfg['backend']['url']}
    module.build = lambda cfg, official, model_cfg: model
    module.capabilities = lambda cfg: caps or {'chunk_steps': 32, 'gripper_command_continuous': True,
                                               'keyframe_memory_client_side': True, 'per_step_head_frame': head_frame}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    rows = registry.BUILTIN + (registry.backend_row(name, module.__name__, package=''),)
    monkeypatch.setattr(registry, 'BUILTIN', rows)
    return model


def test_without_a_backend_block_openwam_is_selected_and_the_configuration_is_untouched(config):
    before = json.dumps(config, sort_keys=True)
    cfg = validate_config(config)
    assert backends.selected_id(cfg) == DEFAULT
    assert backends.select(cfg).__name__ == 'oeh_policy.backends.openwam'
    assert 'backend' not in cfg
    assert json.dumps(config, sort_keys=True) == before


def test_openwam_declares_its_capabilities(config):
    assert backends.capabilities(config) == {'chunk_steps': config['max_chunk_steps'], 'gripper_command_continuous': False,
                                             'keyframe_memory_client_side': False, 'per_step_head_frame': False}


def test_an_unknown_backend_is_refused_by_validate_config(config):
    # Not installed and not on PYTHONPATH: the refusal says both, and how to fix it (the node installs nothing).
    with pytest.raises(ValueError, match=r"no policy backend plugin 'backend.nope'.*oeh_backend_nope is not importable.*PYTHONPATH"):
        validate_config({**config, 'backend': {'plugin': 'nope'}})
    with pytest.raises(ValueError, match='backend takes'):
        validate_config({**config, 'backend': 'wallx'})


def test_a_backend_plugin_is_selected_by_short_or_full_name_and_validates_its_own_block(config, monkeypatch):
    stub_backend(monkeypatch)
    with pytest.raises(ValueError, match='stub needs url'):
        validate_config({**config, 'backend': {'plugin': 'stub'}})
    for name in ('stub', 'backend.stub'):
        cfg = validate_config({**config, 'backend': {'plugin': name, 'url': 'ws://x'}})
        assert backends.select(cfg).__name__ == 'oeh_backend_stub'
        assert backends.capabilities(cfg)['per_step_head_frame'] is True
    # OpenWAM's validator is indifferent to a configuration that selects another backend, and vice versa.
    assert not plugins.active(cfg, DEFAULT) and plugins.active(cfg, 'backend.stub')


def test_the_capability_key_set_is_locked(config, monkeypatch):
    stub_backend(monkeypatch, caps={'chunk_steps': 1})
    with pytest.raises(ValueError, match='declares'):
        backends.capabilities({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}})
    stub_backend(monkeypatch, caps={key: 'yes' for key in CAPABILITY_KEYS})
    with pytest.raises(ValueError, match='must be int'):
        backends.capabilities({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}})


def test_a_backend_package_whose_own_import_fails_is_not_reported_as_missing(config, monkeypatch, tmp_path):
    package = tmp_path / 'oeh_backend_broken'
    package.mkdir()
    (package / '__init__.py').write_text('import no_such_dependency_xyz\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match='no_such_dependency_xyz'):
        validate_config({**config, 'backend': {'plugin': 'broken'}})


def test_a_backend_package_on_pythonpath_is_discovered_without_an_entry_point(config, monkeypatch, tmp_path):
    package = tmp_path / 'oeh_backend_found'
    package.mkdir()
    (package / '__init__.py').write_text(
        'from oeh_policy.backends import selected_id\n'
        'enabled = lambda cfg: selected_id(cfg) == "backend.found"\n'
        'validate_config = lambda cfg: None\n'
        'capabilities = lambda cfg: {"chunk_steps": 1, "gripper_command_continuous": False,'
        ' "keyframe_memory_client_side": False, "per_step_head_frame": False}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(registry.DISCOVERED, 'backend.found', raising=False)
    cfg = validate_config({**config, 'backend': {'plugin': 'found'}})
    assert backends.select(cfg).__name__ == 'oeh_backend_found'
    assert registry.DISCOVERED['backend.found'].id == 'backend.found'


def test_an_entry_point_may_not_replace_openwam(monkeypatch):
    monkeypatch.setattr(registry, 'entry_points', lambda group: [SimpleNamespace(name='openwam', value='x:y')])
    registry.external_backends.cache_clear()
    with pytest.raises(ValueError, match="oeh_policy's own"):
        registry.external_backends()
    registry.external_backends.cache_clear()


def test_the_gateway_forwards_head_frames_only_for_a_backend_that_asks(config, tmp_path, monkeypatch):
    stub_backend(monkeypatch)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(config))
    environ = {'OEH_EVAL_INTERNAL_CONFIG': json.dumps({'policy_config': str(frozen)})}
    assert backend_head_frame({}) is False
    assert backend_head_frame(environ) is False
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}}))
    assert backend_head_frame(environ) is True
    stub_backend(monkeypatch, head_frame=False)
    assert backend_head_frame(environ) is False


def test_the_model_endpoint_drives_a_backend_plugin_and_routes_head_frames_to_it(config, tmp_path, monkeypatch):
    from oeh_policy.model import Model
    model_object = stub_backend(monkeypatch)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}}))
    sidecar = tmp_path / 'events.jsonl'
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.setenv('ROBODOJO_RUN_ID', 'synthetic-backend')
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(sidecar))
    model = Model({'action_type': 'ee'})
    assert model.backend is model_object
    assert model.capabilities['per_step_head_frame'] is True
    reported = json.loads((sidecar.parent / 'runtime-config-policy.json').read_text())
    assert reported['constructor_args'] == {'backend': 'stub', 'url': 'ws://x'}
    calls = []
    model.runtime = SimpleNamespace(after_action=lambda **obs: calls.append(obs) or _done())
    monkeypatch.setattr(model, '_call', lambda coro: coro)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    model.after_action({'ticket': 1, 'action': {}, 'state': {'s': 1}, 'terminal': False, 'head_frame': frame})
    assert len(model_object.frames) == 1 and model_object.frames[0][0] is frame and model_object.frames[0][1] == {'s': 1}
    assert calls == [{'ticket': 1, 'action': {}, 'state': {'s': 1}, 'terminal': False}]


def _done():
    return None


def test_a_head_frame_to_a_backend_object_without_record_frame_is_dropped_as_before_the_seam(config, tmp_path, monkeypatch):
    # develop's after_action: the frame goes to record_frame when the backend object has one, else nowhere, never to the
    # runtime (the gateway sends one only under OEH_ACK_HEAD_FRAME=1 or a declared per_step_head_frame).
    from oeh_policy.model import Model
    model_object = stub_backend(monkeypatch, head_frame=False)
    del model_object.record_frame
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stub', 'url': 'ws://x'}}))
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.setenv('ROBODOJO_RUN_ID', 'synthetic-backend')
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(tmp_path / 'events.jsonl'))
    model = Model({'action_type': 'ee'})
    calls = []
    model.runtime = SimpleNamespace(after_action=lambda **obs: calls.append(obs) or _done())
    monkeypatch.setattr(model, '_call', lambda coro: coro)
    model.after_action({'ticket': 1, 'action': {}, 'state': {}, 'terminal': False, 'head_frame': None})
    assert calls == [{'ticket': 1, 'action': {}, 'state': {}, 'terminal': False}]


# develop's class contract (oeh_policy.model.load_backend): a class registered by an entry point `pkg:Class`, named
# `module:attr`, or a package's BACKEND. Its row's code is oeh_policy.backends.classes, which resolves to load_backend.

class StubClassBackend:
    instances = []

    def __init__(self, cfg, model_cfg):
        if not cfg['backend'].get('url'):
            raise ValueError('stub class needs url')
        self.spec, self.frames = dict(cfg['backend']), []
        StubClassBackend.instances.append(self)

    def official_arguments(self):
        return {'backend': 'stubclass', 'url': self.spec['url']}

    def reset(self):
        pass

    def record_frame(self, image, state=None):
        self.frames.append((image, state))


def stub_class_package(monkeypatch, name='stubclass'):
    module = ModuleType(f'oeh_backend_{name}')
    module.BACKEND = StubClassBackend
    module.StubClassBackend = StubClassBackend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(registry.DISCOVERED, f'backend.{name}', raising=False)
    monkeypatch.delitem(registry.DISCOVERED, f'backend.{module.__name__}:StubClassBackend', raising=False)
    return module


def test_a_package_with_BACKEND_is_a_class_row_resolved_by_load_backend(config, monkeypatch):
    from oeh_policy.model import load_backend
    stub_class_package(monkeypatch)
    cfg = validate_config({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}})
    module = backends.select(cfg)
    assert module.__name__ == 'oeh_policy.backends.classes'
    assert registry.DISCOVERED['backend.stubclass'].module == 'backends.classes'
    assert module.load('backend.stubclass') is load_backend('stubclass') is StubClassBackend
    assert backends.capabilities(cfg) is None
    assert plugins.active(cfg, 'backend.stubclass') and not plugins.active(cfg, DEFAULT)
    # load_backend's module:attr form is a class row too.
    cfg = validate_config({**config, 'backend': {'plugin': 'oeh_backend_stubclass:StubClassBackend', 'url': 'ws://x'}})
    assert backends.select(cfg).load(backends.selected_id(cfg)) is StubClassBackend


def test_an_entry_point_naming_a_class_is_a_class_row(monkeypatch):
    monkeypatch.setattr(registry, 'entry_points', lambda group: [SimpleNamespace(name='viaep', value='pkg.mod:Cls'),
                                                                 SimpleNamespace(name='viamodule', value='pkg.mod')])
    registry.external_backends.cache_clear()
    try:
        rows = {row.id: row for row in registry.external_backends()}
    finally:
        registry.external_backends.cache_clear()
    assert rows['backend.viaep'].module == 'backends.classes' and rows['backend.viaep'].package is None
    assert rows['backend.viamodule'].module == 'pkg.mod' and rows['backend.viamodule'].package == ''


def test_the_model_endpoint_constructs_a_class_row_as_before_the_seam(config, tmp_path, monkeypatch):
    from oeh_policy.model import Model
    stub_class_package(monkeypatch)
    StubClassBackend.instances.clear()
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}}))
    sidecar = tmp_path / 'events.jsonl'
    monkeypatch.setenv('OEH_EVAL_INTERNAL_CONFIG', json.dumps({'policy_config': str(frozen)}))
    monkeypatch.setenv('ROBODOJO_RUN_ID', 'synthetic-backend')
    monkeypatch.setenv('OEH_EVAL_EVENTS', str(sidecar))
    model = Model({'action_type': 'ee'})
    assert model.backend is StubClassBackend.instances[-1] and model.capabilities is None
    reported = json.loads((sidecar.parent / 'runtime-config-policy.json').read_text())
    assert (reported['entry'], reported['constructor_args']) == ('model_backend_plugin', {'backend': 'stubclass', 'url': 'ws://x'})
    calls = []
    model.runtime = SimpleNamespace(after_action=lambda **obs: calls.append(obs) or _done())
    monkeypatch.setattr(model, '_call', lambda coro: coro)
    model.after_action({'ticket': 1, 'action': {}, 'state': {'s': 1}, 'terminal': False, 'head_frame': 'frame'})
    assert model.backend.frames == [('frame', {'s': 1})]
    assert calls == [{'ticket': 1, 'action': {}, 'state': {'s': 1}, 'terminal': False}]


def test_the_gateway_switch_for_a_class_row_is_OEH_ACK_HEAD_FRAME(config, tmp_path, monkeypatch):
    stub_class_package(monkeypatch)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps({**config, 'backend': {'plugin': 'stubclass', 'url': 'ws://x'}}))
    environ = {'OEH_EVAL_INTERNAL_CONFIG': json.dumps({'policy_config': str(frozen)})}
    assert backend_head_frame(environ) is False  # a class row declares no capabilities


# Nothing outside the backend seam imports a backend's module: the host files reach it through oeh_policy.backends.
# model.py re-exports the launcher-argument mapping (official_arguments) for oeh_eval's launch parity test; that is the
# one allowed direct import and it is listed here.
HOST_FILES = ('model.py', 'deploy.py', 'contracts.py', 'runtime.py', 'cli.py', 'teacher.py', 'review.py')
ALLOWED = {('model.py', 'oeh_policy.backends.openwam', 'IDENTITY_KEYS'), ('model.py', 'oeh_policy.backends.openwam', 'OEH_ONLY_KEYS'),
           ('model.py', 'oeh_policy.backends.openwam', 'PATH_KEYS'), ('model.py', 'oeh_policy.backends.openwam', '_flag'),
           ('model.py', 'oeh_policy.backends.openwam', 'launcher_arguments')}


def test_host_files_reach_backends_through_the_seam():
    import ast
    from pathlib import Path
    import oeh_policy
    package = Path(oeh_policy.__file__).parent
    found = set()
    for name in HOST_FILES:
        for node in ast.walk(ast.parse((package / name).read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                module = ('oeh_policy.' + (node.module or '')) if node.level else (node.module or '')
                if module.startswith('oeh_policy.backends.') or module.startswith('oeh_backend_'):
                    found |= {(name, module, alias.name) for alias in node.names}
            elif isinstance(node, ast.Import):
                found |= {(name, alias.name, '*') for alias in node.names if alias.name.startswith('oeh_backend_')}
    assert found == ALLOWED


def test_a_new_freeze_records_the_plugin_host_and_seam_sources_in_identity_files(config, tmp_path):
    """cli.freeze: a change to oeh_policy/backends, oeh_policy/plugins or oeh_plugins changes a new freeze's identity.
    Retained configurations are not refrozen, so their bytes stay (charter gate 8)."""
    from pathlib import Path
    import oeh_plugins
    from oeh_policy import backends as backends_package, plugins as plugins_package
    from oeh_policy.cli import freeze
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'normalization_stats.npy').write_bytes(b'synthetic normalization fixture')
    source = tmp_path / 'source'
    (source / 'openwam').mkdir(parents=True)
    (source / 'openwam' / '__init__.py').write_text('# synthetic\n')
    adapter = tmp_path / 'model.py'
    adapter.write_text('# synthetic upstream adapter fixture\n')
    kernel = tmp_path / 'kernel'
    kernel.write_text('identity only')
    config.update(kernel=str(kernel), identity_paths=[str(adapter)],
                  openwam={'ckpt_dir': str(checkpoint), 'openwam_root': str(source), 'action_type': 'ee'})
    template = tmp_path / 'template.json'
    template.write_text(json.dumps(config))
    freeze(template, tmp_path / 'frozen.json')
    recorded = set(json.loads((tmp_path / 'frozen.json').read_text())['identity_files'])
    for folder in (Path(backends_package.__file__).parent, Path(plugins_package.__file__).parent, Path(oeh_plugins.__file__).parent):
        for path in folder.glob('*.py'):
            assert str(path.resolve()) in recorded, path


def test_a_composed_class_row_records_its_package_sources_in_plugins_sha256(config, monkeypatch, tmp_path):
    package = tmp_path / 'oeh_backend_diskclass'
    package.mkdir()
    (package / '__init__.py').write_text('class B:\n    pass\n\n\nBACKEND = B\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(registry.DISCOVERED, 'backend.diskclass', raising=False)
    cfg = validate_config({**config, 'plugins': {'rows': [{'id': 'backend.diskclass', 'config': {'url': 'ws://x'}}]}})
    assert cfg['backend'] == {'plugin': 'diskclass', 'url': 'ws://x'}
    assert backends.select(cfg).__name__ == 'oeh_policy.backends.classes'
    before = plugins.identity(cfg)
    (package / '__init__.py').write_text('class B:\n    pass\n\n\nBACKEND = B  # changed\n')
    assert plugins.identity(cfg) != before


def test_a_backend_module_exporting_both_forms_is_refused(config, monkeypatch, tmp_path):
    # docs/plugin-protocol.md R1.8: the class (BACKEND, or module:attr) or the module contract (build ...), never both.
    package = tmp_path / 'oeh_backend_bothforms'
    package.mkdir()
    (package / '__init__.py').write_text('class B:\n    pass\n\n\nBACKEND = B\n\n\ndef build(cfg, official, model_cfg):\n    return B()\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ('bothforms', 'oeh_backend_bothforms:B'):
        monkeypatch.delitem(registry.DISCOVERED, f'backend.{name}', raising=False)
        with pytest.raises(ValueError, match='exports both a backend class and a module contract'):
            validate_config({**config, 'backend': {'plugin': name}})
