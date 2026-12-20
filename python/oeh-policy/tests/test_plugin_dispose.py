"""Gate G7 on real compositions (docs/plugin-protocol.md §4, §11, §12 A1): oeh_policy's built-in rows and the WallX class row,
validated as a frozen configuration is, activated, then disposed. Afterwards no service key, no listener, no held registry
entry and no live activation remains, and the registry is what it was before the configuration was composed. The host's
own rules (order, rollback, idempotence, late disposers, subprocesses) are pinned with stubs in
python/oeh-plugins/tests/test_lifecycle.py."""
import copy
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from oeh_plugins import ApplyError, DisposeError, Manifest
from oeh_policy import plugins
from oeh_policy.context.action_contract import runtime_tool
from oeh_policy.contracts import digest, validate_config
from oeh_policy.decision import prompt_service, tool_service
from oeh_policy.plugins import registry
from test_review_mode import review_config
from test_review_rescue_cell import GUARD

TRUTH = {'id': 'truth.sim_probe', 'config': {'objects': ['cup'], 'scene': True}}
LOCATE = {'id': 'perception.locate', 'config': {'provider': 'perception', 'socket': '/tmp/oeh-locate-test.sock'}}
WALLX = {'id': 'backend.wallx', 'config': {'url': 'ws://127.0.0.1:9/wallx'}}
NOTHING = {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
# The review teacher's transport row: active by review.teacher.api, which validate_review fills with the default transport
# (E2), so every validated review configuration of these tests activates it.
TRANSPORT = 'decision.transport.openai_responses'
# The frozen contract's prompt sections (E6): active for every configuration, the collect event prompt/sections' default
# listener.
PROMPT = 'decision.prompt.llm_contract'
# The review teacher's tool steps (E7): active for every configuration, the waterfall event tool/schema's listeners in the
# step table's order; the first provides tool.schema.
TOOL = ('tool.schema.review', 'tool.schema.decision_refs', 'tool.schema.review_judgement', 'tool.schema.review_rescue_cell',
        'tool.schema.general_neutral')
# The view rows (context.views), each active for every configuration and a listener of the collect event context/views in
# registry order: the scene metadata views (F8), which provide context.views, then the spatial memory view (F9), then the
# scene images view (F10), then the semantic memory views (F11).
VIEWS = ('context.views.scene_metadata', 'context.views.spatial_memory', 'context.views.scene_images',
         'context.views.semantic_memory')


@pytest.fixture
def review_cfg(config, tmp_path):
    # the rescue-skills block the locate row lowers into (perception locate, observed through the rescue cell)
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True, guard=GUARD,
                         rescue_skills={'enabled': True, 'primitives': ['locate']})


@pytest.fixture
def clean_registry(monkeypatch):
    """No backend row discovered and no entry-point cache yet: the registry before any configuration was composed. The
    monkeypatch puts back whatever another test of this worker left, after the test."""
    monkeypatch.delitem(registry.DISCOVERED, 'backend.wallx', raising=False)
    registry.external_backends.cache_clear()
    yield
    registry.external_backends.cache_clear()


def registry_state():
    """What the registry holds: every manifest id, the discovered rows, the entry-point cache, live activations, held keys."""
    return {'ids': [plugin.id for plugin in registry.plugins()], 'discovered': dict(registry.DISCOVERED),
            'cache': registry.external_backends.cache_info().currsize, 'live': plugins.HOST.activations(),
            'held': dict(plugins.HOST._held)}


def stub_runtime(cfg):
    """What a prompt section reads of a runtime: its configuration, its benchmark, its notes (none); and what a tool step
    reads: its configuration and its method's arms and gripper."""
    return SimpleNamespace(cfg=cfg, contract=SimpleNamespace(benchmark='robodojo'), notes=None,
                           method=SimpleNamespace(arms=('left', 'right'), gripper=True))


def probe_plugin(monkeypatch, *, dispose_raises=False, apply_raises=False):
    """A method plugin of the kind L5 will add: it injects the backend and the scene, listens to three oeh_policy events
    (one of each dispatch mode it uses), provides a service of its own and declares a dispose hook. Its prompt section
    fills an optional slot of its own (decision.prompt orders sections by its slot table, E6), and its tool step an optional
    step of its own (tool.schema runs its steps in its step table's order, E7)."""
    module = ModuleType('oeh_test_probe_plugin')
    calls = []
    module.enabled = lambda cfg: (cfg.get('backend') or {}).get('plugin') == 'wallx'

    def apply(ctx, cfg):
        if apply_raises:
            raise OSError('probe: port in use')
        ctx.provide('decision.probe', {'backend': ctx.activation.service('policy.backend')})
        ctx.on_dispose(lambda: calls.append('disposer'))

    def dispose(ctx):
        calls.append('hook')
        if dispose_raises:
            raise RuntimeError('probe: socket already closed')

    module.apply, module.dispose = apply, dispose
    module.tool = lambda tool, runtime: {**tool, 'probe': True}
    module.STEP = 'probe'
    monkeypatch.setattr(tool_service, 'STEPS', tool_service.STEPS + (tool_service.Step('probe', False),))
    monkeypatch.setattr(tool_service, 'STEP_NAMES', tool_service.STEP_NAMES + ('probe',))
    module.SLOTS = ('probe',)
    module.sections = lambda runtime: (('probe', 'probe section'),)
    monkeypatch.setattr(prompt_service, 'SLOTS', prompt_service.SLOTS + (prompt_service.Slot('probe', '\n\n', '', False),))
    monkeypatch.setattr(prompt_service, 'SLOT_NAMES', prompt_service.SLOT_NAMES + ('probe',))
    module.packet = lambda packet, runtime: packet.update(probe=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest('decision.probe', module.__name__, package='', inject=('policy.backend', 'scene.poses'),
                   provide=('decision.probe',), validate=None, apply='apply', dispose='dispose',
                   on={'tool/schema': 'tool', 'prompt/sections': 'sections', 'packet/build': 'packet'})
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    return calls


def test_a_builtin_and_wallx_composition_disposes_to_the_registry_it_started_from(review_cfg, clean_registry, monkeypatch):
    import oeh_backend_wallx
    calls = probe_plugin(monkeypatch, dispose_raises=True)
    before = registry_state()
    assert 'backend.wallx' not in before['ids'] and before['live'] == () and before['held'] == {}
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, WALLX, LOCATE]}})
    assert cfg['plugins']['composed'] == ['backend.wallx', 'perception.locate', 'truth.sim_probe']
    frozen = json.dumps(cfg, sort_keys=True)

    activation = plugins.activate(cfg)
    # applied by dependency: the probe after the backend and the scene it injects
    assert activation.order == ('truth.sim_probe', 'perception.locate', TRANSPORT, PROMPT, *TOOL, *VIEWS, 'backend.wallx',
                                'decision.probe')
    held = activation.registrations()
    assert held['plugins'] == list(activation.order)
    assert held['services'] == {'context.views': [VIEWS[0]], 'decision.probe': ['decision.probe'], 'decision.prompt': [PROMPT],
                                'decision.transport': [TRANSPORT], 'policy.backend': ['backend.wallx'],
                                'scene.locate': ['perception.locate'], 'scene.poses': ['truth.sim_probe'], 'tool.schema': [TOOL[0]]}
    assert held['listeners'] == {'context/views': list(VIEWS), 'packet/build': ['decision.probe'],
                                 'prompt/sections': [PROMPT, 'decision.probe'], 'tool/schema': [*TOOL, 'decision.probe']}
    assert held['held'] == ['entry_points', 'discovered:backend.wallx']
    assert registry_state()['live'] == (activation,)
    # the services are what the stateless host answers for the same configuration; the class row resolves to WallX
    for key in ('policy.backend', 'scene.poses', 'scene.locate'):
        assert activation.service(key) is plugins.service(cfg, key)
    assert activation.service('policy.backend').load('backend.wallx') is oeh_backend_wallx.WallXBackend
    assert activation.service('decision.probe') == {'backend': plugins.service(cfg, 'policy.backend')}
    # dispatch through the activation is dispatch through the host
    runtime = stub_runtime(cfg)
    tool = activation.waterfall('tool/schema', None, runtime)
    assert tool == plugins.waterfall(cfg, 'tool/schema', None, runtime) == runtime_tool(runtime) and tool['probe'] is True
    answers = activation.collect('prompt/sections', runtime)
    assert answers == plugins.collect(cfg, 'prompt/sections', runtime) and answers[-1] == (('probe', 'probe section'),)
    assert [name for name, _ in answers[0]] == ['review-judgement', 'review-rescue']  # the fixture's two section switches
    packet = {}
    activation.emit('packet/build', packet, None)
    assert packet == {'probe': 1}

    with pytest.raises(DisposeError, match=r"plugin decision.probe: dispose hook: RuntimeError\('probe: socket already closed'\)") as raised:
        activation.dispose()
    assert [(plugin, step) for plugin, step, _ in raised.value.errors] == [('decision.probe', 'dispose hook')]
    assert calls == ['hook', 'disposer']  # the hook first, the plugin's own disposer still ran after it raised
    assert activation.registrations() == NOTHING
    assert registry_state() == before  # no discovered row, no cache, no live activation, nothing held
    with pytest.raises(RuntimeError, match='disposed'):
        activation.service('policy.backend')
    with pytest.raises(RuntimeError, match='disposed'):
        activation.waterfall('tool/schema', {}, None)
    # the configuration is untouched and composes again to the same bytes (validation discovers the row again)
    assert json.dumps(cfg, sort_keys=True) == frozen
    assert digest(validate_config(json.loads(frozen))) == digest(json.loads(frozen))


def test_the_default_openwam_composition_disposes_to_nothing(review_cfg, clean_registry):
    before = registry_state()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, LOCATE]}})
    activation = plugins.activate(cfg)
    assert activation.order == ('backend.openwam', 'truth.sim_probe', 'perception.locate', TRANSPORT, PROMPT, *TOOL, *VIEWS)
    held = activation.registrations()
    assert held['services'] == {'context.views': [VIEWS[0]], 'decision.prompt': [PROMPT], 'decision.transport': [TRANSPORT],
                                'policy.backend': ['backend.openwam'], 'scene.locate': ['perception.locate'],
                                'scene.poses': ['truth.sim_probe'], 'tool.schema': [TOOL[0]]}
    assert held['listeners'] == {'context/views': list(VIEWS), 'prompt/sections': [PROMPT], 'tool/schema': list(TOOL)}
    assert held['held'] == ['entry_points']  # openwam is built in
    activation.dispose()
    assert activation.registrations() == NOTHING and registry_state() == before


def test_disposing_the_backend_takes_the_plugins_that_inject_it(review_cfg, clean_registry, monkeypatch):
    calls = probe_plugin(monkeypatch)
    before = registry_state()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, WALLX, LOCATE]}})
    activation = plugins.activate(cfg)
    activation.dispose('backend.wallx')
    assert calls == ['hook', 'disposer']
    held = activation.registrations()
    assert held['plugins'] == ['truth.sim_probe', 'perception.locate', TRANSPORT, PROMPT, *TOOL, *VIEWS]
    assert held['services'] == {'context.views': [VIEWS[0]], 'decision.prompt': [PROMPT], 'decision.transport': [TRANSPORT],
                                'scene.locate': ['perception.locate'], 'scene.poses': ['truth.sim_probe'], 'tool.schema': [TOOL[0]]}
    # the probe's listeners went with it
    assert held['listeners'] == {'context/views': list(VIEWS), 'prompt/sections': [PROMPT], 'tool/schema': list(TOOL)}
    assert activation.service('scene.poses') is plugins.service(cfg, 'scene.poses')
    with pytest.raises(RuntimeError, match='its provider backend.wallx was disposed'):
        activation.service('policy.backend')
    answers = activation.collect('prompt/sections', stub_runtime(cfg))
    assert [[name for name, _ in answer] for answer in answers] == [['review-judgement', 'review-rescue']]  # the probe's is gone
    activation.dispose()
    assert activation.registrations() == NOTHING and registry_state() == before


def test_a_failed_apply_in_a_real_composition_leaves_the_registry_as_it_was(review_cfg, clean_registry, monkeypatch):
    probe_plugin(monkeypatch, apply_raises=True)
    before = registry_state()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, WALLX, LOCATE]}})
    with pytest.raises(ApplyError, match=r"plugin decision.probe: apply failed: OSError\('probe: port in use'\); "
                                         r"disposed \['decision.probe', 'backend.wallx', 'context.views.semantic_memory', 'context.views.scene_images', "
                                         r"'context.views.spatial_memory', 'context.views.scene_metadata', "
                                         r"'tool.schema.general_neutral', 'tool.schema.review_rescue_cell', "
                                         r"'tool.schema.review_judgement', 'tool.schema.decision_refs', 'tool.schema.review', "
                                         r"'decision.prompt.llm_contract', "
                                         r"'decision.transport.openai_responses', "
                                         r"'perception.locate', 'truth.sim_probe'\]"):
        plugins.activate(cfg)
    assert registry_state() == before


def test_plugins_without_apply_leave_validate_config_byte_identical(config, tmp_path, clean_registry):
    """G1: no manifest of today's registry names a hook, and activating then disposing changes no byte of what
    validate_config returns, with or without plugin rows."""
    assert all(plugin.apply is None and plugin.dispose is None for plugin in registry.plugins())
    plain = copy.deepcopy(config)
    (tmp_path / 'review').mkdir()
    (tmp_path / 'rows').mkdir()
    review = review_config(copy.deepcopy(config), tmp_path / 'review', 'http://127.0.0.1:9/v1')
    rows = review_config(copy.deepcopy(config), tmp_path / 'rows', 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True,
                         guard=GUARD, rescue_skills={'enabled': True, 'primitives': ['locate']})
    for raw in (plain, review, {**rows, 'plugins': {'rows': [TRUTH, WALLX, LOCATE]}}):
        cfg = validate_config(copy.deepcopy(raw))
        encoded = json.dumps(cfg, sort_keys=True)
        plugins.activate(cfg).dispose()
        assert json.dumps(cfg, sort_keys=True) == encoded
        again = validate_config(copy.deepcopy(raw))
        assert json.dumps(again, sort_keys=True) == encoded and digest(again) == digest(cfg)
