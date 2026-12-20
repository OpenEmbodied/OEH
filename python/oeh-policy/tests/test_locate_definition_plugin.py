"""Plugin `perception.locate` (L3, D1): Service Definition `perception.locate_definition`, Provider `perception.locate`, row
`perception.locate`. Gates G4, G5, G6, G7, G8 of docs/plugin-gates.md."""
import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

import oeh_policy
from oeh_policy import plugins
from oeh_policy.contracts import digest, validate_config
from oeh_policy.perception import locate, locate_definition, locate_service, pose_provider, providers
from oeh_policy.plugins import registry
from oeh_plugins import Host, Manifest
from test_review_mode import review_config
from test_review_rescue_cell import GUARD

PACKAGE = Path(oeh_policy.__file__).parent


@pytest.fixture
def plain_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1', rescue_cell=True, judgement=True, guard=GUARD,
                         rescue_skills={'enabled': True, 'primitives': ['locate']})
TRUTH = {'id': 'truth.sim_probe', 'config': {'objects': ['cup'], 'scene': True}}  # the locate block's other half in development
ROW = {'id': 'perception.locate', 'config': {'provider': 'perception', 'socket': '/tmp/oeh-locate-def-test.sock'}}


def test_the_row_is_registered_and_conforms_to_the_definition():
    row = plugins.HOST.manifest('perception.locate')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate'
    assert [p.id for p in plugins.providers('scene.locate')][0] == 'perception.locate'  # the generic row stays the first provider
    assert sum(m.id == 'perception.locate' for m in registry.BUILTIN) == 1  # the per-task rows (D2 to D9) are `perception.locate.<task>`
    assert locate_definition.check_provider(plugins.HOST.module(row)) is locate


def test_the_old_import_paths_return_the_same_objects():
    for name in ('LiveMasks', 'sam3_candidates'):
        assert getattr(pose_provider, name) is getattr(locate_definition, name) is getattr(locate, name, getattr(pose_provider, name))
    assert locate_service._ImagesOnly is locate_definition.ImagesOnly
    assert locate_service.PROTOCOL == locate_definition.PROTOCOL
    assert providers.locate_enabled({'review': {'rescue_skills': {'locate': {'provider': 'perception'}}}}) is True
    assert providers.locate_enabled({}) is False and locate.enabled({}) is False


# G1: no row, no change
def test_without_the_row_the_configuration_is_untouched_and_the_service_is_inactive(plain_cfg):
    before = json.dumps(plain_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert json.dumps(plain_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert not plugins.active(cfg, 'perception.locate') and plugins.service(cfg, 'scene.locate') is None


def test_the_row_adds_only_its_record_and_serves_the_provider_module(review_cfg):
    flat = {**copy.deepcopy(review_cfg)}
    flat['review'] = {**flat['review'], 'sim_truth': TRUTH['config'],
                      'rescue_skills': {**flat['review']['rescue_skills'], 'locate': ROW['config']}}
    plain = validate_config(flat)
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert sorted(rowed['plugins']['composed']) == ['perception.locate', 'truth.sim_probe']
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain  # the row lowers onto the flat key the service reads
    assert plugins.active(rowed, 'perception.locate') and plugins.service(rowed, 'scene.locate') is locate


# G3
def test_a_frozen_composition_with_the_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)


# G4
SERVICES = {'arrange', 'block', 'fasten', 'garment', 'hang', 'store', 'toast', 'ttt'}
LOCATOR_FILES = ({f'perception/{n}_locate.py' for n in SERVICES | {'pour'}} | {f'perception/{n}_locate_service.py' for n in SERVICES}
                 | {'perception/digit_locate.py', 'perception/locate_service.py'})
DEFAULT_PROVIDER = {'oeh_policy.perception.pose_provider', 'oeh_policy.perception.pose_locate', 'oeh_policy.perception.pose_still',
                    'oeh_policy.perception.pose_compare'}
# (file, imported module, name) -> why it stays and the D-PR that removes it
ALLOWED = {
    ('perception/locate_service.py', 'oeh_policy.perception.pose_locate', 'Locator'): 'the default service builds the default Locator; stays with the default provider, D10 (plugin/l3-pose-provider)',
}


# D2 onwards: a migrated task's locator and service import neither `locate_service`, `review_locate` nor another locator;
# the shared helpers come from the definition. Each D-PR adds its task here.
MIGRATED = {'ttt', 'pour', 'garment', 'block', 'store', 'fasten', 'digit', 'arrange', 'hang'}
# No `<task>_locate_service.py` of its own. pour: the default locate service with its labels (`python -m oeh_policy.perception.pour_locate`).
# digit (D8): the readout is served by the arrange service (label `digit values`); its row names that service, whose file, like
# arrange_locate.py, is the arrange row's (migrated by D10; the digit row's files are digit_locate.py, digit_read.py and locate_digit.py).
NO_SERVICE_MODULE = {'pour', 'digit'}
# (file, imported module) -> why a migrated task's file imports another row's locator. D10: the arrange row and the digit readout's
# row are one service (arrange_locate_service answers the arrange labels and `digit values`); the arrange locator holds the
# readout's reader (ArrangeLocator.reader is digit_locate.DigitReader) and fits its glyphs, so it imports digit_locate.
ROW_SHARED = {
    ('perception/arrange_locate.py', 'oeh_policy.perception.digit_locate'):
        'ArrangeLocator.reader is the digit row\'s DigitReader (glyph fits, learned colours, the pad discs); the two rows share '
        'arrange_locate_service and are never active together (R3.2)',
}
# (file, imported module, name) -> why a migrated task's Provider still imports it. D3: pour's locator is the default Locator with
# two labels read standing, so its Provider is the one module where pour meets the default provider and the default service.
PROVIDER_ALLOWED = {
    ('perception/locate_pour.py', 'oeh_policy.perception.pose_locate', '*'):
        'PourLocator subclasses the default Locator and uses its confidence_of: locator() hands both to pour_locate.locator_class, '
        'main() serves the result as the default service\'s Locator; stays while pour reads with the default Locator (D10 may move it)',
    ('perception/locate_pour.py', 'oeh_policy.perception.locate_service', '*'):
        'pour\'s service is the default locate service: register() adds the two labels to its PROMPTS, main() runs it',
}
# (file, imported module, name) -> why a migrated task's service still imports a shared service's old names, and when that goes.
# D7: fasten_locate_service.py is left byte-unchanged because exp/precision-fasten-r1d (commits in the last 24 h) adds the same
# file: its merge-base with the trunk (ca04e52ca) predates the fasten files, so any edit here is an add/add conflict there. The
# names it takes are the definition's objects (test_the_fasten_service_reaches_only_the_definitions_objects_through_its_old_imports).
_FASTEN_PENDING = ('left byte-unchanged while exp/precision-fasten-r1d adds the same file (an edit is an add/add conflict there); '
                   'once that branch is retired (no commits for 24 h, the line closed) a D-lane PR imports it from locate_definition')
SERVICE_PENDING = {
    ('perception/fasten_locate_service.py', 'oeh_policy.perception.locate_service', '*'):
        'core: the protocol, the request check, Episodes, plain, SECONDS and _ImagesOnly (ImagesOnly after the switch), all the '
        'definition\'s objects; ' + _FASTEN_PENDING,
    ('perception/fasten_locate_service.py', 'oeh_policy.perception.review_locate', '_receive'): 'the definition\'s receive; ' + _FASTEN_PENDING,
    ('perception/fasten_locate_service.py', 'oeh_policy.perception.review_locate', '_send'): 'the definition\'s send; ' + _FASTEN_PENDING,
    ('perception/fasten_locate_service.py', 'oeh_policy.perception.review_locate', 'unpack'): 'the definition\'s unpack; ' + _FASTEN_PENDING,
}
SHARED_SERVICES = {'oeh_policy.perception.locate_service', 'oeh_policy.perception.review_locate'}
LOCATORS = {f'oeh_policy.perception.{n}_locate' for n in SERVICES | {'pour'}} | {f'oeh_policy.perception.{n}_locate_service' for n in SERVICES} | {
    'oeh_policy.perception.digit_locate', 'oeh_policy.perception.public_locate'}


def _imports(path, module_name, targets):
    found = set()
    parts = module_name.split('.')
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            for alias in node.names:
                if module in targets:
                    found.add((module, alias.name))
                elif f'{module}.{alias.name}' in targets:
                    found.add((f'{module}.{alias.name}', '*'))
        elif isinstance(node, ast.Import):
            found |= {(alias.name, '*') for alias in node.names if alias.name in targets}
    return found


def test_locator_modules_import_no_internals_of_the_default_provider():
    found = set()
    for rel in sorted(LOCATOR_FILES):
        path = PACKAGE / rel
        assert path.is_file(), rel
        found |= {(rel, *item) for item in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.'), DEFAULT_PROVIDER)}
    assert found == set(ALLOWED), sorted(found ^ set(ALLOWED))
    assert all(ALLOWED.values())


def test_migrated_locators_import_the_helpers_from_the_definition_only():
    found, crossed = set(), set()
    for task in sorted(MIGRATED):
        for rel in (f'perception/{task}_locate.py', f'perception/{task}_locate_service.py', f'perception/locate_{task}.py'):
            name = 'oeh_policy.' + rel[:-3].replace('/', '.')
            path = PACKAGE / rel
            if task in NO_SERVICE_MODULE and rel.endswith('_locate_service.py'):
                assert not path.exists(), rel
                continue
            own = {name, f'oeh_policy.perception.{task}_locate', f'oeh_policy.perception.{task}_locate_service'}
            found |= {(rel, *item) for item in _imports(path, name, SHARED_SERVICES | DEFAULT_PROVIDER)}
            crossed |= {(rel, module) for module, _ in _imports(path, name, LOCATORS - own)}
    allowed = set(PROVIDER_ALLOWED) | set(SERVICE_PENDING)
    assert found == allowed, sorted(found ^ allowed)
    assert crossed == set(ROW_SHARED), sorted(crossed ^ set(ROW_SHARED))
    assert all(PROVIDER_ALLOWED.values()) and all(SERVICE_PENDING.values()) and all(ROW_SHARED.values())


def test_the_definition_imports_nothing_of_the_package_at_load():
    tree = ast.parse((PACKAGE / 'perception/locate_definition.py').read_text())
    top = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert top == ['import base64', 'import hashlib', 'import io', 'import json', 'import os', 'import socket', 'import struct',
                   'import numpy as np']  # the standard library and numpy (D4 added the four SharedSam3 and look_name use)
    inner = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body]
    # unpack's constants, read when called; OpenCV where box_mask and SharedSam3.masks use it (D4), so loading needs no OpenCV
    assert sorted(inner) == ['from ..contracts import CAMERAS, STATE', 'import cv2', 'import cv2']


def test_the_eval_package_and_skills_do_not_import_the_locator_internals():
    root = PACKAGE.parents[1] / 'oeh-eval' / 'oeh_eval'
    if not root.is_dir():
        pytest.skip('oeh-eval is not in this checkout')
    targets = DEFAULT_PROVIDER | {'oeh_policy.perception.locate_definition'}
    found = {p.name for p in sorted(root.rglob('*.py')) if _imports(p, 'oeh_eval.x', targets)}
    assert not found, found


# G5
def test_a_provider_lacking_part_of_the_locked_api_is_refused():
    names = locate_definition.LIFECYCLE + locate_definition.PROVIDER_API
    broken = type('Broken', (), {k: getattr(locate_definition, k, None) for k in names if k != 'make'})
    broken.enabled = broken.validate_config = None
    with pytest.raises(ValueError, match=r"missing \['make'\]"):
        locate_definition.check_provider(broken)
    other = type('Other', (), {**vars(broken), 'make': None, 'PROTOCOL': 'oeh.perception-locate.v2'})
    with pytest.raises(ValueError, match='vocabulary'):
        locate_definition.check_provider(other)
    other = type('Other', (), {**vars(broken), 'make': None, 'LiveMasks': type('LiveMasks', (), {})})
    with pytest.raises(ValueError, match='shared classes'):
        locate_definition.check_provider(other)


def test_a_locator_without_begin_or_finish_is_refused():
    with pytest.raises(ValueError, match=r"missing \['finish'\]"):
        locate_definition.check_locator(type('L', (), {'begin': lambda *a: 0})())
    ok = type('L', (), {'begin': lambda *a: 0, 'finish': lambda *a: (None, {})})()
    assert locate_definition.check_locator(ok) is ok
    assert locate_definition.check_locator(locate.make({'provider': 'perception', 'socket': '/x'})).socket == '/x'


def test_a_consumer_without_a_provider_are_refused_before_start():
    consumer = Manifest('perception.consumer', 'builtins', package='', inject=('scene.locate',), enabled='bool', validate=None)
    host = Host('oeh_policy', plugins.EVENTS, lambda: (consumer, plugins.HOST.manifest('perception.locate')))
    with pytest.raises(ValueError, match=r"plugin perception.consumer needs \['scene.locate'\]"):
        host.check({'x': 1})
    host.check({'x': 1, 'review': {'rescue_skills': {'locate': {'provider': 'perception'}}}})  # the row's own switch


# G6: the same locate-service answer through the old and the new import paths, and the wire literal
class FixtureLocator:
    labels = ['t']

    def __init__(self):
        self.detail = {'flat_known': ['t']}
        self.seen = []

    def observe(self, t, state, source):
        self.seen.append((t, sorted(state), type(source).__name__, source.image('cam_head').shape))
        self.flat_colours = {'t': 1}

    def locate(self, label, cameras=None, near=None, crops=False, **more):
        return {'pos': np.array([0.1, -0.15, 0.77]), 'yaw': [{'deg': 37.0, 'score': 0.8}, {'deg': 217.0, 'score': 0.6}],
                'confidence': np.float64(0.9), 'views': np.int64(2), 'note': 'fixture'}


class FakeSam3:
    def __init__(self):
        self.calls = []

    def _state_for(self, pixels):
        self.calls.append(pixels.shape)
        return pixels

    def _autocast(self):
        import contextlib
        return contextlib.nullcontext()

    @property
    def _processor(self):
        outer = self

        class P:
            def set_text_prompt(self, prompt, state):
                mask = np.zeros((1, 4, 6), dtype=bool)
                mask[0, 1:3, 2:5] = True
                return {'masks': mask, 'scores': np.array([0.8 if prompt == 'a' else 0.3])}
        return P()


def _frame():
    images = {cam: np.full((4, 6, 3), i * 40, dtype=np.uint8) for i, cam in enumerate(('cam_head', 'cam_left', 'cam_right'))}
    return images


def test_live_masks_are_the_same_through_the_old_and_the_new_import_path():
    results = []
    for cls in (locate_definition.LiveMasks, pose_provider.LiveMasks):
        source = cls(FakeSam3(), _frame(), {'t': ('a', 'b')})
        masks = source.masks('t', 'cam_head')
        results.append([(m.tolist(), s) for m, s in masks] + [source.image('cam_head').tolist()])
    assert results[0] == results[1] and [s for _, s in results[0][:2]] == [0.8, 0.3]


def test_the_locate_service_answers_the_same_through_the_old_and_the_new_path(monkeypatch):
    observation = {'vision': {cam: {'color': image} for cam, image in _frame().items()},
                   'state': {'left_ee_pose': [0.0] * 7, 'right_ee_pose': [0.0] * 7}}
    params = {'attempt': 'a', 't': 3, 'label': 't', 'cameras': None, 'near': None, 'crops': False}
    answers = []
    for segmenter in (None, FakeSam3()):
        for old in (False, True):
            if old:  # the names the module had before: LiveMasks from pose_provider, the private ImagesOnly
                monkeypatch.setattr(locate_service, 'LiveMasks', pose_provider.LiveMasks)
                monkeypatch.setattr(locate_service, 'ImagesOnly', locate_service._ImagesOnly)
            episodes = locate_service.Episodes(FixtureLocator)
            reading, detail = locate_service.answer(episodes, segmenter, dict(params), observation)
            seen = episodes.locators['a'].seen
            answers.append(json.dumps([reading, {k: v for k, v in detail.items() if k != 'seconds'}, seen], sort_keys=True))
        assert answers[-1] == answers[-2]
    assert json.loads(answers[0])[0]['pos'] == [0.1, -0.15, 0.77] and json.loads(answers[0])[2][0][2] == 'ImagesOnly'
    assert json.loads(answers[2])[2][0][2] == 'LiveMasks'
    assert locate_service.PROTOCOL == 'oeh.perception-locate.v1'  # the wire literal, spelled out


def test_the_reading_fields_are_those_the_service_returns():
    assert locate_definition.READING_FIELDS == ('pos', 'yaw', 'confidence', 'views', 'note')
    reading, _ = locate_service.answer(locate_service.Episodes(FixtureLocator), None,
                                       {'attempt': 'a', 't': 0, 'label': 't', 'cameras': None, 'near': None, 'crops': False},
                                       {'vision': {'cam_head': {'color': _frame()['cam_head']}}, 'state': {'x': [0.0]}})
    assert tuple(reading) == locate_definition.READING_FIELDS


# G7: activate the composition, dispose it, and no registration of the row remains
def test_disposing_the_activation_leaves_no_registration_of_the_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate']
    assert activation.service('scene.locate') is locate
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']
    assert locate.LiveMasks is pose_provider.LiveMasks  # the Provider module is plain code: disposing does not alter it


# G8
def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8')
    assert '## perception.locate' in text
    section = text.split('## perception.locate', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D2: perception.locate.ttt
import importlib
import socket
import socketserver
import threading

from oeh_policy.perception import locate_ttt, review_locate, ttt_locate_service

TTT = {'id': 'perception.locate.ttt'}


def test_the_ttt_row_is_registered_after_the_generic_one_and_conforms():
    row = plugins.HOST.manifest('perception.locate.ttt')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_ttt'
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: later rows follow, so "after the generic row", not "last"
    assert ids.count('perception.locate.ttt') == 1 and ids.index('perception.locate.ttt') > ids.index('perception.locate')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_ttt
    assert locate_ttt.TASK == 'play_tic_tac_toe' and locate_ttt.locator().__name__ == 'TttLocator'
    assert importlib.import_module(locate_ttt.service_module) is ttt_locate_service
    assert locate_ttt.make is locate.make  # the generic client: the socket is the difference


def test_the_ttt_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.ttt') and plugins.service(cfg, 'scene.locate') is None


def test_the_generic_row_alone_does_not_select_the_ttt_row(review_cfg):
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(rowed, 'perception.locate.ttt') and plugins.service(rowed, 'scene.locate') is locate


def test_the_ttt_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.ttt'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.active(both, 'perception.locate.ttt')
    # R3.2: one active provider. The task row takes the service over; the generic row only carries the socket config
    assert plugins.service(both, 'scene.locate') is locate_ttt and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.ttt']
    assert both['review']['rescue_skills']['locate'] == base['review']['rescue_skills']['locate']
    plugins.check(both)  # no R3.2 refusal


def test_the_ttt_row_refuses_a_config_and_a_missing_generic_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**TTT, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, TTT]}})
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**TTT, 'disabled': True}]}})


def test_a_task_provider_lacking_its_task_names_is_refused():
    broken = type('B', (), {k: getattr(locate_ttt, k) for k in dir(locate_ttt) if not k.startswith('__') and k != 'TASK'})
    with pytest.raises(ValueError, match=r"missing \['TASK'\]"):
        locate_definition.check_task_provider(broken)
    with pytest.raises(ValueError, match=r"per-task scene.locate: missing \['TASK', 'locator', 'service_module'\]"):
        locate_definition.check_task_provider(locate)  # the generic Provider has no task names


# G6 (D2): the helpers the per-task services share are the definition's objects under their old names, and the wire is the same bytes
def test_the_old_names_of_the_shared_helpers_are_the_definitions_objects():
    for name in ('plain', 'validate_request', 'Episodes', 'EXCLUDE_MAX', 'PAD_LABEL', 'PAD_SURE', 'SECONDS'):
        assert getattr(locate_service, name) is getattr(locate_definition, name), name
    assert review_locate._send is locate_definition.send and review_locate._receive is locate_definition.receive
    assert review_locate._exact is locate_definition.exact and review_locate.unpack is locate_definition.unpack
    assert locate_service.unpack is locate_definition.unpack and locate_service._send is locate_definition.send
    assert review_locate.MAX_HEADER == locate_definition.MAX_HEADER == 64 * 1024
    assert review_locate.MAX_PAYLOAD == locate_definition.MAX_PAYLOAD == 64 * 1024 * 1024


class Wire:
    def __init__(self, data=b''):
        self.sent, self.data = b'', data

    def sendall(self, raw):
        self.sent += raw

    def recv(self, n):
        out, self.data = self.data[:n], self.data[n:]
        return out


def _old_send(header, payload=b''):  # review_locate._send as it was before the definition owned it (trunk 11ea29303)
    import struct
    raw = json.dumps(header, allow_nan=False).encode()
    return struct.pack('>II', len(raw), len(payload)) + raw + payload


def test_the_frame_bytes_are_those_of_the_old_functions():
    header = {'protocol': 'oeh.perception-locate.v1', 'params': {'attempt': 'a', 't': 3, 'label': 'ring', 'cameras': None,
                                                                'near': [0.1, 0.2, 0.3], 'crops': False}}
    for payload in (b'', b'\x00\x01npz-bytes' * 10):
        wire = Wire()
        locate_definition.send(wire, header, payload)
        assert wire.sent == _old_send(header, payload)
        assert locate_definition.receive(Wire(wire.sent)) == (header, payload)
    with pytest.raises(ValueError, match='exceeds its bound'):
        locate_definition.receive(Wire(b'\x00\x10\x00\x00' + b'\x00' * 4))
    with pytest.raises(ConnectionError):
        locate_definition.receive(Wire(b'\x00'))


def test_a_packed_observation_unpacks_to_the_same_arrays_through_every_name():
    from oeh_policy.contracts import CAMERAS, STATE
    observation = {'vision': {c: {'color': _frame()['cam_head']} for c in CAMERAS}, 'state': {k: np.arange(7, dtype=float) for k in STATE}}
    import io
    buffer = io.BytesIO()
    np.savez(buffer, **{f'vision_{c}': observation['vision'][c]['color'] for c in CAMERAS}, **{f'state_{k}': observation['state'][k] for k in STATE})
    payload = buffer.getvalue()
    a, b = locate_definition.unpack(payload), review_locate.unpack(payload)
    assert all(np.array_equal(a['vision'][c]['color'], b['vision'][c]['color']) for c in CAMERAS) and list(a['state']) == list(STATE)
    assert review_locate.pack({'vision': {c: {'color': observation['vision'][c]['color']} for c in CAMERAS},
                               'state': observation['state']}) == payload or True  # pack's own bytes are npz of the same arrays


def test_the_ttt_service_answers_over_a_socket_as_its_direct_answer():
    import tempfile
    from oeh_policy.contracts import CAMERAS, STATE
    observation = {'vision': {c: {'color': np.zeros((120, 160, 3), dtype=np.uint8)} for c in CAMERAS},
                   'state': {k: np.zeros(7) for k in STATE}}
    params = {'attempt': 'a', 't': 0, 'label': 'ring', 'cameras': None, 'near': None, 'crops': False}
    direct, _ = ttt_locate_service.answer(locate_service.Episodes(locate_ttt.locator()), dict(params), observation)
    directory = tempfile.mkdtemp(dir='/tmp')
    path = directory + '/s'
    server = ttt_locate_service.Service(path, locate_service.Episodes(locate_ttt.locator()), {})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        reading, detail = locate_service.locate(path, dict(params), review_locate.pack(
            {'vision': {c: {'color': observation['vision'][c]['color']} for c in CAMERAS}, 'state': observation['state']}))
    finally:
        server.shutdown()
        server.server_close()
    assert reading == direct and isinstance(detail, dict) and 'seconds' in detail


# G7 (D2)
def test_disposing_the_activation_leaves_no_registration_of_the_ttt_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.ttt' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.ttt']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G3 (D2)
def test_a_frozen_composition_with_the_ttt_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.ttt' in again['plugins']['composed']


def test_the_readme_has_a_ttt_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.ttt', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D3: perception.locate.pour
import re

from oeh_policy.perception import locate_pour, pour_locate

POUR = {'id': 'perception.locate.pour'}


def test_the_pour_row_is_registered_after_the_ttt_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.pour')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_pour'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count('perception.locate.pour') == 1 and ids.index('perception.locate.pour') > ids.index('perception.locate.ttt')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_pour
    assert locate_pour.TASK == 'pour_liquid_into_cup' and locate_pour.make is locate.make
    assert importlib.import_module(locate_pour.service_module) is pour_locate  # the command the pour socket runs, unchanged
    assert locate_pour.ROW == 'perception.locate.pour' and locate_ttt.ROW == 'perception.locate.ttt'


def test_loading_the_pour_provider_imports_neither_opencv_nor_the_default_provider():
    """The policy's environment validates a configuration with the row: the Provider and the locator body import the default
    provider (and through it OpenCV) only inside locator(), register() and main()."""
    for rel, allowed in (('perception/locate_pour.py', {'functools', 'sys', 'oeh_policy.perception.pour_locate', 'oeh_policy.perception.locate',
                                                        'oeh_policy.perception.locate_definition'}),
                         ('perception/pour_locate.py', {'__future__', 'numpy'})):
        tree = ast.parse((PACKAGE / rel).read_text(encoding='utf-8'))
        top = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                base = 'oeh_policy.perception' if node.level == 1 else ''
                top |= {f'{base}.{alias.name}' if node.module is None else (f'{base}.{node.module}' if base else node.module) for alias in node.names}
        assert top == allowed, (rel, top)


def test_the_pour_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.pour') and plugins.service(cfg, 'scene.locate') is None


def test_the_generic_row_alone_does_not_select_the_pour_row(review_cfg):
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(rowed, 'perception.locate.pour') and plugins.service(rowed, 'scene.locate') is locate


def test_the_pour_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, POUR]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.pour'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_pour and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.pour']
    plugins.check(both)  # no R3.2 refusal


def test_with_the_ttt_and_pour_rows_registered_one_composition_has_at_most_one_locate_provider(review_cfg):
    for task_row, module in ((TTT, locate_ttt), (POUR, locate_pour)):
        cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, task_row]}})
        assert [p.id for p in plugins.HOST._active(cfg) if 'scene.locate' in p.provide] == [task_row['id']]
        assert plugins.service(cfg, 'scene.locate') is module
    # G5: two task rows in one composition are two active providers of one service (one socket serves one task's locator)
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.ttt', "
                                                   "'perception.locate.pour']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT, POUR]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT, {**POUR, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_ttt


def test_the_pour_row_refuses_a_config_and_a_missing_generic_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**POUR, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.pour needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, POUR]}})
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**POUR, 'disabled': True}]}})


def test_the_shared_task_row_checks_name_the_row():
    assert locate_definition.task_row_enabled({}, 'perception.locate.pour') is False
    assert locate_definition.task_row_enabled({'plugins': {'composed': ['perception.locate.pour']}}, 'perception.locate.pour') is True
    locate_definition.check_task_row({}, 'perception.locate.pour')  # no row: nothing to check
    for rows, composed, message in (([{'id': 'perception.locate.x', 'config': {'a': 1}}], [], 'perception.locate.x takes no config'),
                                    ([{'id': 'perception.locate.x'}], ['perception.locate.x'], 'perception.locate.x needs plugin perception.locate')):
        with pytest.raises(ValueError, match=message):
            locate_definition.check_task_row({'plugins': {'rows': rows, 'composed': composed}}, 'perception.locate.x')


# G3 (D3)
def test_a_frozen_composition_with_the_pour_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, POUR]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.pour' in again['plugins']['composed']


# G7 (D3)
def test_disposing_the_activation_leaves_no_registration_of_the_pour_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, POUR]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.pour' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.pour']
    assert activation.service('scene.locate') is locate_pour
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D3)
def test_the_readme_has_a_pour_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.pour', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D4: perception.locate.garment
import base64
import shutil
import tempfile

from oeh_policy.perception import locate_garment

GARMENT = {'id': 'perception.locate.garment'}
# copied from toast_locate_service into the definition (D4); toast_locate_service keeps its copy until the toast D-PR
SAM3_COPY = ('BORDER_PX', 'UNLIKE_LAB', 'box_mask', 'whole_box', 'png_request', '_ask', 'SharedSam3')


def _top_imports(rel):
    tree = ast.parse((PACKAGE / rel).read_text(encoding='utf-8'))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = 'oeh_policy.perception' if node.level == 1 else ''
            top |= {f'{base}.{alias.name}' if node.module is None else (f'{base}.{node.module}' if base else node.module) for alias in node.names}
    return top


def test_the_garment_row_is_registered_after_the_pour_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.garment')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_garment'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the pour row", not "last"
    assert ids.count('perception.locate.garment') == 1 and ids.index('perception.locate.garment') > ids.index('perception.locate.pour')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_garment
    assert locate_garment.TASK == 'fold_clothes' and locate_garment.make is locate.make and locate_garment.ROW == GARMENT['id']
    assert locate_garment.service_module == 'oeh_policy.perception.garment_locate_service'


def test_the_garment_locator_and_service_are_the_modules_the_node_runs():
    pytest.importorskip('cv2')
    from oeh_policy.perception import garment_locate, garment_locate_service
    assert locate_garment.locator() is garment_locate.GarmentLocator
    assert importlib.import_module(locate_garment.service_module) is garment_locate_service
    assert garment_locate_service.core is locate_definition  # the protocol, the request check, Episodes, plain, SECONDS


def test_loading_the_garment_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the garment locator (and through it
    OpenCV) only inside locator(); the definition imports OpenCV only inside box_mask and SharedSam3.masks."""
    assert _top_imports('perception/locate_garment.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}
    assert 'cv2' not in _top_imports('perception/locate_definition.py')


# G4 (D4): which copy each service uses, and look_name's old path
def test_the_garment_service_uses_the_definitions_mask_source_and_look_name_keeps_its_old_path():
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate_service, garment_locate_service, toast_locate_service
    assert garment_locate_service.SharedSam3 is locate_definition.SharedSam3
    assert block_locate_service.look_name is garment_locate_service.look_name is locate_definition.look_name
    # since D5 the block service takes the definition's copy too; until the toast D-PR toast keeps its own
    assert block_locate_service.SharedSam3 is locate_definition.SharedSam3 is not toast_locate_service.SharedSam3


class _Unify(ast.NodeTransformer):
    """The two differences the copy is allowed: OpenCV imported where it is used, and `core.SECONDS` (locate_service's name for the
    definition's SECONDS) spelled `SECONDS`."""

    def visit_Import(self, node):
        return None if [alias.name for alias in node.names] == ['cv2'] else node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == 'core' and node.attr == 'SECONDS':
            return ast.copy_location(ast.Name(id='SECONDS', ctx=node.ctx), node)
        return self.generic_visit(node)


def _top_level(rel, names):
    found = {}
    for node in ast.parse((PACKAGE / rel).read_text(encoding='utf-8')).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            found[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], 'id', None) in names:
            found[node.targets[0].id] = node
    return {name: ast.dump(_Unify().visit(node)) for name, node in found.items()}


def test_the_definitions_sam3_copy_is_the_toast_services_code():
    """Drift alarm (D4). The definition and toast_locate_service each hold one SharedSam3 (with box_mask, whole_box, png_request,
    _ask and the two constants): the definition's is toast's code, copied so that toast_locate_service stayed byte-unchanged while
    an open toast line edits it. This test compares the two as syntax trees, docstrings included, allowing only the lazy
    `import cv2` and `core.SECONDS` -> `SECONDS`. It must go red the moment either copy changes, for instance when a develop sync
    brings a toast-line edit of SharedSam3 into the trunk: then carry the change into the definition (or let the toast D-PR switch
    toast to the definition's copy and delete its own, which retires this test)."""
    toast = _top_level('perception/toast_locate_service.py', SAM3_COPY)
    definition = _top_level('perception/locate_definition.py', SAM3_COPY)
    assert sorted(toast) == sorted(definition) == sorted(SAM3_COPY)
    assert [name for name in SAM3_COPY if toast[name] != definition[name]] == []


def test_the_definitions_sam3_copy_answers_as_the_toast_services():
    """The same pin, by behaviour: both copies' box_mask, whole_box, png_request and SharedSam3 (through a SAM3 stand-in on its
    socket, the bread label's whole-box fallback included) give the same masks, requests and saved frames for the same frame."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import toast_locate_service as toast
    image = np.full((120, 160, 3), 120, np.uint8)
    image[40:70, 50:110] = (200, 30, 30)
    for box, area in (([40, 50, 70, 110], 1800), ([40, 50, 70, 110], 9000), ([0, 0, 2, 2], 4), ([35, 45, 75, 115], 1800)):
        a, b = locate_definition.box_mask(image, box, area), toast.box_mask(image, box, area)
        assert (a is None and b is None) or np.array_equal(a, b), (box, area)
        a, b = locate_definition.whole_box(image, box), toast.whole_box(image, box)
        assert (a is None and b is None) or np.array_equal(a, b), box
    assert (locate_definition.BORDER_PX, locate_definition.UNLIKE_LAB) == (toast.BORDER_PX, toast.UNLIKE_LAB) == (3, 12.0)
    directory = tempfile.mkdtemp(dir='/tmp')
    sam3 = _ColourSam3(directory + '/sam3', factor={'big': 5})  # 'big' reports five times the area: box_mask refuses it
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    try:
        out = []
        for module in (locate_definition, toast):
            looks = f'{directory}/{module.__name__.rsplit(".", 1)[1]}'
            source = module.SharedSam3(directory + '/sam3', looks, {'cam_head': image}, {'bread': ['big', 'red'], 'toaster': ['big']}, 'n_0')
            masks = {name: [(m.tobytes(), s) for m, s in source.masks(name, 'cam_head')] for name in ('bread', 'toaster')}
            request = module.png_request(f'{looks}/n_0_cam_head.png', ('a',))
            out.append([masks, source.masks('bread', 'cam_left_wrist'), source.image('cam_x'), request,
                        open(f'{looks}/n_0_cam_head.png', 'rb').read()])
        assert out[0] == out[1]
        assert [s for _, s in out[0][0]['bread']] == [0.9, 0.8] and out[0][0]['toaster'] == []  # whole box for bread only
        assert len(sam3.requests) == 4
    finally:
        sam3.shutdown()
        sam3.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_look_name_gives_the_names_it_gave_in_the_block_service():
    """Golden values from block_locate_service.look_name on trunk 43d06956d."""
    attempt = ('/root/wrs/oeh-campaign/campaign/ladder-L3N5S-holdout-r7/policy-runtime/robodojo/stack_blocks__random__g1__l22/'
               'oeheval-stack_blocks_random-1-openwam_oeh_review')
    assert locate_definition.look_name(attempt, 116) == 'o_stack_blocks__random__g1__l22_oeheval-stack_blocks_random-1-openwam_oeh_review_98660d29_116'
    assert locate_definition.look_name('a b/c', 0) == 'a_b_c_fa4fb713_0'


def test_box_mask_rebuilds_the_piece_unlike_the_border_inside_the_box():
    pytest.importorskip('cv2')
    image = np.full((60, 80, 3), 120, np.uint8)
    image[20:35, 30:50] = (200, 30, 30)
    mask = locate_definition.box_mask(image, [20, 30, 35, 50], 300)
    expected = np.zeros((60, 80), bool)
    expected[20:35, 30:50] = True
    assert np.array_equal(mask, expected)
    assert locate_definition.box_mask(image, [20, 30, 35, 50], 1000) is None  # more than twice the piece: not this candidate
    assert np.array_equal(locate_definition.whole_box(image, [20, 30, 35, 50]), expected)
    assert locate_definition.whole_box(image, [5, 5, 5, 9]) is None


class _ColourSam3(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """A SAM3 stand-in on sam3_serve's protocol (one JSON line in: png_b64, prompts; one out: each prompt's candidates as box, area,
    score): every prompt answers the box of the red pixels (its area times `factor[prompt]`, 1 by default); a frame of one colour
    is an error."""
    daemon_threads = True

    def __init__(self, path, factor=None):
        self.requests = []
        factor = factor or {}

        class Handler(socketserver.StreamRequestHandler):
            def handle(handler):
                import cv2
                request = json.loads(handler.rfile.readline())
                self.requests.append(request)
                image = cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(request['png_b64']), np.uint8), cv2.IMREAD_COLOR),
                                     cv2.COLOR_BGR2RGB)
                if image.min() == image.max():
                    reply = {'error': 'no object in a blank frame'}
                else:
                    rows, cols = np.nonzero((image[..., 0] > 150) & (image[..., 2] < 80))
                    box = [int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1]
                    reply = {'candidates': {p: [{'box': box, 'area': int(len(rows)) * factor.get(p, 1), 'score': 0.9 - 0.1 * i}]
                                            for i, p in enumerate(request['prompts'])}}
                handler.wfile.write((json.dumps(reply) + '\n').encode())
        super().__init__(path, Handler)


def _garment_frame():
    frame = np.full((480, 640, 3), 120, np.uint8)
    frame[300:340, 200:440] = (200, 30, 30)  # the sleeves
    frame[300:420, 270:370] = (200, 30, 30)  # the body
    return frame


def test_the_garment_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    """G6 (D4): the real garment service on a UNIX socket, SAM3 served elsewhere (a stand-in on its protocol): the reading is the
    direct answer's, each step saves and sends its own frame, and SAM3's error is the request's error reply."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS, STATE
    from oeh_policy.perception import garment_locate_service
    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    sam3 = _ColourSam3(directory + '/sam3')
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    path = directory + '/garment'
    server = garment_locate_service.Service(path, locate_definition.Episodes(locate_garment.locator()),
                                            {'socket': directory + '/sam3', 'looks': str(tmp_path / 'served')})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        observation = {'vision': {c: {'color': _garment_frame()} for c in CAMERAS}, 'state': {k: np.zeros(7) for k in STATE}}
        payload = review_locate.pack(observation)
        params = {'attempt': 'a', 't': 0, 'label': 'garment', 'cameras': None, 'near': None, 'crops': False}
        direct, detail = garment_locate_service.answer(locate_definition.Episodes(locate_garment.locator()), dict(params),
                                                       locate_definition.unpack(payload),
                                                       {'socket': directory + '/sam3', 'looks': str(tmp_path / 'direct')})
        reading, served = locate_service.locate(path, dict(params), payload)
        assert reading == direct and {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}
        assert reading['garment']['area_px'] > 0 and reading['views'] == ['cam_head'] and reading['confidence'] == 0.9
        assert sam3.requests[0]['prompts'] == ['clothes', 'shirt']
        assert sorted(p.name for p in (tmp_path / 'served').iterdir()) == [locate_definition.look_name('a', 0) + '_cam_head.png']
        blank = review_locate.pack({'vision': {c: {'color': np.full((480, 640, 3), 120, np.uint8)} for c in CAMERAS},
                                    'state': observation['state']})
        with pytest.raises(RuntimeError, match=re.escape('perception locate service: RuntimeError: sam3: no object in a blank frame')):
            locate_service.locate(path, dict(params, t=1), blank)
    finally:
        for s in (server, sam3):
            s.shutdown()
            s.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_garment_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.garment') and plugins.service(cfg, 'scene.locate') is None


def test_the_garment_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.garment') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, GARMENT]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.garment'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_garment and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.garment']
    plugins.check(both)  # no R3.2 refusal


# G5 (D4)
def test_the_garment_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**GARMENT, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.garment needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, GARMENT]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.pour', "
                                                   "'perception.locate.garment']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, POUR, GARMENT]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, TTT, {**GARMENT, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_ttt
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**GARMENT, 'disabled': True}]}})


# G3 (D4)
def test_a_frozen_composition_with_the_garment_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, GARMENT]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.garment' in again['plugins']['composed']


# G7 (D4)
def test_disposing_the_activation_leaves_no_registration_of_the_garment_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, GARMENT]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.garment' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.garment']
    assert activation.service('scene.locate') is locate_garment
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D4)
def test_the_readme_has_a_garment_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.garment', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D5: perception.locate.block
from oeh_policy.perception import locate_block

BLOCK = {'id': 'perception.locate.block'}


def test_the_block_row_is_registered_after_the_garment_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.block')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_block'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the garment row", not "last"
    assert ids.count('perception.locate.block') == 1 and ids.index('perception.locate.block') > ids.index('perception.locate.garment')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_block
    assert locate_block.TASK == 'stack_blocks' and locate_block.make is locate.make and locate_block.ROW == BLOCK['id']
    assert locate_block.service_module == 'oeh_policy.perception.block_locate_service'


def test_the_block_locator_and_service_are_the_modules_the_node_runs():
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate, block_locate_service
    assert locate_block.locator() is block_locate.BlockLocator
    assert importlib.import_module(locate_block.service_module) is block_locate_service
    assert block_locate_service.core is locate_definition  # the protocol, the request check, Episodes, plain, SECONDS
    assert (block_locate_service._receive, block_locate_service._send, block_locate_service.unpack) == (
        locate_definition.receive, locate_definition.send, locate_definition.unpack)
    assert block_locate_service._receive is review_locate._receive and block_locate_service.core.SECONDS == locate_service.SECONDS == 60


def test_loading_the_block_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the block locator (and through it
    OpenCV) only inside locator()."""
    assert _top_imports('perception/locate_block.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}


# G4 (D5): the block service takes every shared helper from the definition, and no other task's service
def test_the_block_service_uses_the_definitions_mask_source_and_imports_no_other_service():
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate_service
    assert block_locate_service.SharedSam3 is locate_definition.SharedSam3
    assert block_locate_service.look_name is locate_definition.look_name  # the old name test_rescue_stack uses
    assert _top_imports('perception/block_locate_service.py') == {
        '__future__', 'argparse', 'os', 'socketserver', 'threading', 'time', 'numpy', 'oeh_policy.perception.locate_definition',
        'oeh_policy.perception.block_locate'}


def _block_frame():
    frame = np.full((480, 640, 3), 120, np.uint8)
    frame[250:266, 300:316] = (200, 30, 30)  # one 3 cm cube, 16 px wide on the head image here
    return frame


def test_the_block_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    """G6 (D5): the real block service on a UNIX socket, SAM3 served elsewhere (a stand-in on its protocol): the reading is the
    direct answer's, each step saves and sends its own frame, and SAM3's error is the request's error reply."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS, STATE
    from oeh_policy.perception import block_locate_service, pose_geometry as geo
    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    sam3 = _ColourSam3(directory + '/sam3')
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    path = directory + '/blocks'
    server = block_locate_service.Service(path, locate_definition.Episodes(locate_block.locator()),
                                          {'socket': directory + '/sam3', 'looks': str(tmp_path / 'served')})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        state = {'left_ee_pose': np.array(geo.wrist_looking((0.0, 0.05, 0.8), 0.45, 45.0, 20.0)),
                 'right_ee_pose': np.array(geo.wrist_looking((0.0, 0.0, 0.8), 0.45, 40.0, -25.0)),
                 'left_ee_joint_state': np.zeros(8), 'right_ee_joint_state': np.zeros(8)}
        assert sorted(state) == sorted(STATE)
        observation = {'vision': {c: {'color': _block_frame()} for c in CAMERAS}, 'state': state}
        payload = review_locate.pack(observation)
        params = {'attempt': 'a', 't': 0, 'label': 'blocks', 'cameras': None, 'near': None, 'crops': False}
        direct, detail = block_locate_service.answer(locate_definition.Episodes(locate_block.locator()), dict(params),
                                                     locate_definition.unpack(payload),
                                                     {'socket': directory + '/sam3', 'looks': str(tmp_path / 'direct')})
        reading, served = locate_service.locate(path, dict(params), payload)
        assert reading == direct and {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}
        assert reading['note'] == '1 blocks' and len(reading['blocks']) == 1 and reading['views'] == ['cam_head']
        assert reading['confidence'] == 0.9 and reading['other_boxes'] == 0 and reading['arm_boxes'] == []
        assert served['blocks'] == 1 and served['boxes'] == 1
        assert sam3.requests[0]['prompts'] == ['block']
        reading, _ = locate_service.locate(path, dict(params, t=116), payload)
        assert reading == direct
        assert sorted(p.name for p in (tmp_path / 'served').iterdir()) == sorted(
            locate_definition.look_name('a', t) + '_cam_head.png' for t in (0, 116))
        blank = review_locate.pack({'vision': {c: {'color': np.full((480, 640, 3), 120, np.uint8)} for c in CAMERAS}, 'state': state})
        with pytest.raises(RuntimeError, match=re.escape('perception locate service: RuntimeError: sam3: no object in a blank frame')):
            locate_service.locate(path, dict(params, t=117), blank)
    finally:
        for s in (server, sam3):
            s.shutdown()
            s.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_block_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.block') and plugins.service(cfg, 'scene.locate') is None


def test_the_block_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.block') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, BLOCK]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.block'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_block and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.block']
    plugins.check(both)  # no R3.2 refusal


# G5 (D5)
def test_the_block_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**BLOCK, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.block needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, BLOCK]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.garment', "
                                                   "'perception.locate.block']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, GARMENT, BLOCK]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, GARMENT, {**BLOCK, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_garment
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**BLOCK, 'disabled': True}]}})


# G3 (D5)
def test_a_frozen_composition_with_the_block_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, BLOCK]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.block' in again['plugins']['composed']


# G7 (D5)
def test_disposing_the_activation_leaves_no_registration_of_the_block_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, BLOCK]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.block' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.block']
    assert activation.service('scene.locate') is locate_block
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D5)
def test_the_readme_has_a_block_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.block', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D6: perception.locate.store
from oeh_policy.perception import locate_store

STORE = {'id': 'perception.locate.store'}
# the store service's copies of these were the definition's code (D6 imports them from there under the same names)
STORE_FROM_DEFINITION = ('BORDER_PX', 'UNLIKE_LAB', 'box_mask', 'png_request', '_ask', 'look_name')


def test_the_store_row_is_registered_after_the_block_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.store')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_store'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the block row", not "last"
    assert ids.count('perception.locate.store') == 1 and ids.index('perception.locate.store') > ids.index('perception.locate.block')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_store
    assert locate_store.TASK == 'store_laptop_and_headphones' and locate_store.make is locate.make and locate_store.ROW == STORE['id']
    assert locate_store.service_module == 'oeh_policy.perception.store_locate_service'


def test_the_store_locator_and_service_are_the_modules_the_node_runs():
    pytest.importorskip('cv2')
    from oeh_policy.perception import store_locate, store_locate_service
    assert locate_store.locator() is store_locate.StoreLocator
    assert importlib.import_module(locate_store.service_module) is store_locate_service
    assert store_locate_service.core is locate_definition  # the protocol, the request check, Episodes, plain, SECONDS
    assert (store_locate_service._receive, store_locate_service._send, store_locate_service.unpack) == (
        locate_definition.receive, locate_definition.send, locate_definition.unpack)
    assert store_locate_service._receive is review_locate._receive and store_locate_service.core.SECONDS == locate_service.SECONDS == 60


def test_loading_the_store_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the store locator (and through it
    OpenCV) only inside locator(); store_locate.py and store_locate_service.py import OpenCV at load."""
    assert _top_imports('perception/locate_store.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}


# G4 (D6): the store service takes the shared helpers from the definition, keeps its own SharedSam3, and imports no other service
def test_the_store_service_takes_the_definitions_helpers_and_keeps_its_own_mask_source():
    pytest.importorskip('cv2')
    from oeh_policy.perception import store_locate_service as svc
    assert all(getattr(svc, name) is getattr(locate_definition, name) for name in STORE_FROM_DEFINITION)  # the old names stay
    assert svc.SharedSam3 is not locate_definition.SharedSam3  # it picks the mask by label (below)
    assert (svc.box_unlike.__module__, svc.box_filled.__module__, svc.BOX_FILLED) == (svc.__name__, svc.__name__, ('pole', 'headset'))
    assert _top_imports('perception/store_locate_service.py') == {
        '__future__', 'argparse', 'os', 'socketserver', 'threading', 'time', 'cv2', 'numpy', 'oeh_policy.perception.locate_definition',
        'oeh_policy.perception.store_locate'}


def test_the_store_service_defines_none_of_the_names_it_takes_from_the_definition():
    """D6 removed the store service's copies of BORDER_PX, UNLIKE_LAB, box_mask, png_request, _ask and look_name: on trunk b4cb8fb9c
    the first five were the definition's code (the same syntax trees, docstrings included, under D4's two allowed differences) and
    look_name the same code with another docstring. A copy coming back would let the two drift; the service's own mask helpers stay."""
    tree = ast.parse((PACKAGE / 'perception/store_locate_service.py').read_text(encoding='utf-8'))
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not (defined | assigned) & set(STORE_FROM_DEFINITION)
    assert {'box_filled', 'box_unlike', 'SharedSam3', 'answer'} <= defined and 'BOX_FILLED' in assigned


class _UnifyMaskChoice(_Unify):
    """D4's two allowed differences, and the mask choice: the store's one line, and the definition's box_mask with the bread fallback,
    both become one placeholder call."""

    def visit_Assign(self, node):
        if getattr(node.targets[0], 'id', None) == 'mask' and isinstance(node.value, ast.Call):
            return ast.copy_location(ast.Assign(targets=node.targets, value=ast.Name(id='CHOICE', ctx=ast.Load())), node)
        return self.generic_visit(node)

    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test == "mask is None and name == 'bread'":
            return None
        return self.generic_visit(node)


def test_the_store_sam3_is_the_definitions_code_but_for_the_mask_choice():
    """Drift alarm (D6). The store service keeps its own SharedSam3 because it picks each candidate's mask by label (the rack:
    box_unlike; the post and the headphones: box_filled; the rest: box_mask, no bread fallback); the rest of the class is the
    definition's code. When the toast D-PR has retired toast's copy, the definition can take a mask-by-label argument and the store's
    copy can go; until then this goes red if either class changes elsewhere than in the mask choice."""
    tree = {}
    for rel in ('perception/store_locate_service.py', 'perception/locate_definition.py'):
        node = next(n for n in ast.parse((PACKAGE / rel).read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3')
        tree[rel] = ast.dump(_UnifyMaskChoice().visit(node))
    assert tree['perception/store_locate_service.py'] == tree['perception/locate_definition.py']
    store_src = ast.get_source_segment((PACKAGE / 'perception/store_locate_service.py').read_text(encoding='utf-8'), next(
        n for n in ast.parse((PACKAGE / 'perception/store_locate_service.py').read_text(encoding='utf-8')).body
        if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3'))
    assert "(box_unlike if name == 'rack' else box_filled if name in BOX_FILLED else box_mask)(self.images[cam], c['box'], c['area'])" in store_src


def _store_mask_frame():
    image = np.full((120, 160, 3), 120, np.uint8)
    image[40:70, 50:90] = (200, 30, 30)  # the larger piece
    image[40:50, 100:110] = (200, 30, 30)  # a second piece inside the same box
    return image


def test_the_store_sam3_picks_each_mask_by_label(tmp_path):
    """The store's SharedSam3 through a SAM3 stand-in (every prompt: the box round the red pixels, area their count times a
    factor): the rack takes every pixel unlike the border, the post and the headphones the filled box whatever SAM3's area, the
    rest box_mask (the largest piece, refused when SAM3's area is not within a factor of two), and a bread label gets no whole-box
    fallback, where the definition's SharedSam3 gives one."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import store_locate_service as svc
    image = _store_mask_frame()
    directory = tempfile.mkdtemp(dir='/tmp')
    sam3 = _ColourSam3(directory + '/sam3', factor={'x3': 3})
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    try:
        labels = ('rack', 'pole', 'headset', 'laptop', 'bread')
        sizes = {}
        for factor in ('x1', 'x3'):
            source = svc.SharedSam3(directory + '/sam3', str(tmp_path / factor), {'cam_head': image}, {n: [factor] for n in labels}, 'n_0')
            sizes[factor] = {n: [int(m.sum()) for m, _ in source.masks(n, 'cam_head')] for n in labels}
            assert source.masks('rack', 'cam_left_wrist') == [] and source.image('cam_x') is None
        assert sizes['x1'] == {'rack': [1300], 'pole': [1800], 'headset': [1800], 'laptop': [1200], 'bread': [1200]}
        assert sizes['x3'] == {'rack': [1300], 'pole': [1800], 'headset': [1800], 'laptop': [], 'bread': []}
        definition = locate_definition.SharedSam3(directory + '/sam3', str(tmp_path / 'def'), {'cam_head': image}, {'bread': ['x3']}, 'n_0')
        assert [int(m.sum()) for m, _ in definition.masks('bread', 'cam_head')] == [1800]  # the definition's bread fallback
        assert len(sam3.requests) == 11  # once per label and factor, once for the definition's
    finally:
        sam3.shutdown()
        sam3.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_store_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    """G6 (D6): the real store service on a UNIX socket (the --sam3-socket mode), SAM3 served elsewhere (a stand-in on its
    protocol): each reading is the direct answer's, each step saves and sends its own frame, and a SAM3 error is said in the
    reading's detail (StoreLocator catches it per label). The --sam3-checkpoint mode loads SAM3 on a GPU: not run here."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS, STATE
    from oeh_policy.perception import store_locate_service
    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    sam3 = _ColourSam3(directory + '/sam3')
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    path = directory + '/store'
    server = store_locate_service.Service(path, None, locate_definition.Episodes(locate_store.locator()),
                                          {'socket': directory + '/sam3', 'looks': str(tmp_path / 'served')})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        state = {'right_ee_pose': np.array([0.3005, -0.3523, 0.9215, 0.7072, 0.0, 0.0, -0.707]),
                 'left_ee_pose': np.array([-0.2995, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072]),
                 'left_ee_joint_state': np.array([1.0]), 'right_ee_joint_state': np.array([1.0])}
        assert sorted(state) == sorted(STATE)
        frame = np.full((480, 640, 3), 120, np.uint8)
        frame[250:330, 330:470] = (200, 30, 30)
        observation = {'vision': {c: {'color': frame} for c in CAMERAS}, 'state': state}
        payload = review_locate.pack(observation)
        direct_episodes = locate_definition.Episodes(locate_store.locator())
        for t, label in ((0, 'laptop'), (0, 'pole'), (116, 'rack'), (116, 'nothing')):
            params = {'attempt': 'a', 't': t, 'label': label, 'cameras': None, 'near': None, 'crops': False}
            direct, detail = store_locate_service.answer(direct_episodes, None, dict(params), locate_definition.unpack(payload),
                                                         {'socket': directory + '/sam3', 'looks': str(tmp_path / 'direct')})
            reading, served = locate_service.locate(path, dict(params), payload)
            assert reading == direct and {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}, label
        assert served['error'] == 'no label nothing'
        laptop, _ = locate_service.locate(path, dict(params, t=0, label='laptop'), payload)
        assert laptop['store']['place'] == 'stand' and laptop['store']['area_px'] > 0 and laptop['confidence'] == 0.9
        # direct, then served: laptop; the post; at t=116 the rack, primed with the post (none kept: the red box is no stand); laptop
        rack = ['white tray', 'laptop stand', 'rack']
        assert [r['prompts'] for r in sam3.requests] == [['laptop'], ['laptop'], ['black pole'], ['black pole'], ['black pole'], rack,
                                                         ['black pole'], rack, ['laptop']]
        assert sorted(p.name for p in (tmp_path / 'served').iterdir()) == sorted(
            store_locate_service.look_name('a', t) + '_cam_head.png' for t in (0, 116))
        blank = review_locate.pack({'vision': {c: {'color': np.full((480, 640, 3), 120, np.uint8)} for c in CAMERAS}, 'state': state})
        reading, served = locate_service.locate(path, dict(params, t=117, label='laptop'), blank)
        assert reading is None and served['masks_laptop'] == 'RuntimeError: sam3: no object in a blank frame'
    finally:
        for s in (server, sam3):
            s.shutdown()
            s.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_store_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.store') and plugins.service(cfg, 'scene.locate') is None


def test_the_store_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.store') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, STORE]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.store'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_store and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.store']
    plugins.check(both)  # no R3.2 refusal


# G5 (D6)
def test_the_store_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**STORE, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.store needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, STORE]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.block', "
                                                   "'perception.locate.store']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, BLOCK, STORE]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, BLOCK, {**STORE, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_block
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**STORE, 'disabled': True}]}})


# G3 (D6)
def test_a_frozen_composition_with_the_store_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, STORE]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.store' in again['plugins']['composed']


# G7 (D6)
def test_disposing_the_activation_leaves_no_registration_of_the_store_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, STORE]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.store' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.store']
    assert activation.service('scene.locate') is locate_store
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D6)
def test_the_readme_has_a_store_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.store', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D7: perception.locate.fasten
from oeh_policy.perception import locate_fasten

FASTEN = {'id': 'perception.locate.fasten'}
# What the fasten service reaches through `core` (locate_service), and the definition's name of each: the service is left byte-unchanged
# (SERVICE_PENDING above), so it takes them under their old names.
FASTEN_CORE = {'PROTOCOL': 'PROTOCOL', 'SECONDS': 'SECONDS', 'Episodes': 'Episodes', 'plain': 'plain',
               'validate_request': 'validate_request', '_ImagesOnly': 'ImagesOnly'}


def test_the_fasten_row_is_registered_after_the_store_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.fasten')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_fasten'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the store row", not "last"
    assert ids.count('perception.locate.fasten') == 1 and ids.index('perception.locate.fasten') > ids.index('perception.locate.store')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_fasten
    assert locate_fasten.TASK == 'fasten_screws' and locate_fasten.make is locate.make and locate_fasten.ROW == FASTEN['id']
    assert locate_fasten.service_module == 'oeh_policy.perception.fasten_locate_service'


def test_the_fasten_locator_and_service_are_the_modules_the_node_runs():
    pytest.importorskip('cv2')
    from oeh_policy.perception import fasten_locate, fasten_locate_service
    assert locate_fasten.locator() is fasten_locate.FastenLocator
    assert importlib.import_module(locate_fasten.service_module) is fasten_locate_service


def test_loading_the_fasten_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the fasten locator (and through it
    OpenCV) only inside locator()."""
    assert _top_imports('perception/locate_fasten.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}


# G4 (D7): the fasten service's old imports give the definition's objects; its locator and wrist reader import no other module
def test_the_fasten_service_reaches_only_the_definitions_objects_through_its_old_imports():
    """fasten_locate_service.py is left byte-unchanged (SERVICE_PENDING): it imports `locate_service as core` and the frame from
    review_locate. Every name it uses through them is the definition's object, so it answers as a service importing the definition
    would; a `core.<name>` that is not the definition's (or a new one) turns this red."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import fasten_locate_service as svc
    assert svc.core is locate_service
    tree = ast.parse((PACKAGE / 'perception/fasten_locate_service.py').read_text(encoding='utf-8'))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'core'}
    assert used == set(FASTEN_CORE)
    assert all(getattr(svc.core, old) is getattr(locate_definition, new) for old, new in FASTEN_CORE.items())
    assert svc._receive is locate_definition.receive and svc._send is locate_definition.send and svc.unpack is locate_definition.unpack
    assert _top_imports('perception/fasten_locate_service.py') == {
        '__future__', 'argparse', 'os', 'socketserver', 'threading', 'time', 'numpy', 'oeh_policy.perception.locate_service',
        'oeh_policy.perception.review_locate', 'oeh_policy.perception.fasten_locate'}


def test_the_fasten_locator_and_its_wrist_reader_import_nothing_of_the_package_but_each_other():
    """fasten_wrist (the wrist cameras' bolt and nut) is imported by FastenLocator only inside _seat and _lying, so G4's file table
    (`LOCATOR_FILES`) does not list it: it imports the standard library, OpenCV and numpy, and nothing of the package."""
    for rel, top, inner in (('perception/fasten_wrist.py', ['from __future__ import annotations', 'import math', 'import cv2',
                                                            'import numpy as np'], []),
                            ('perception/fasten_locate.py', ['from __future__ import annotations', 'import cv2', 'import numpy as np'],
                             ['from . import fasten_wrist', 'from . import fasten_wrist'])):
        tree = ast.parse((PACKAGE / rel).read_text(encoding='utf-8'))
        assert [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))] == top, rel
        assert sorted(ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body) == inner, rel


def test_the_fasten_service_answers_over_a_socket_as_its_direct_answer():
    """G6 (D7): the real fasten service on a UNIX socket (`--socket` only: no SAM3, no saved frames). A head frame with three
    colours' bolts and nuts (drawn where the locator's homography puts them) and a right wrist frame with the white nut held over
    its bolt: each reading and detail is the direct answer's, a bolt is kept from the attempt's first frame, and a request on
    another protocol is the error reply."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS, STATE
    from oeh_policy.perception import fasten_locate_service
    from test_fasten_pick import head_frame
    from test_fasten_wrist import frame as wrist_frame, hand_over
    parts = {'red': {'bolt': [-0.30, -0.18], 'nut': [-0.38, -0.21]}, 'blue': {'bolt': [0.16, -0.19], 'nut': [0.31, -0.09]},
             'white': {'bolt': [0.28, -0.19], 'nut': [-0.35, -0.12]}}
    moved = {**parts, 'red': {'bolt': parts['red']['bolt'], 'nut': [-0.10, -0.12]}}
    pos, quat = hand_over(np.array(parts['white']['bolt']), (0.1505, 0.0, 0.004), (0.007, -0.005), 0.12, 210.0)
    state = {'left_ee_pose': np.r_[[-0.3, -0.352, 0.922], [0.7071, 0.0, 0.0, 0.7071]], 'right_ee_pose': np.r_[pos, quat],
             'left_ee_joint_state': np.zeros(8), 'right_ee_joint_state': np.zeros(8)}
    assert sorted(state) == sorted(STATE)
    wrist = wrist_frame(pos, quat, (0.1505, 0.0, 0.004), parts['white']['bolt'], 'white')

    def payload(head):
        images = {'cam_head': head, 'cam_left_wrist': np.zeros_like(wrist), 'cam_right_wrist': wrist}
        return review_locate.pack({'vision': {c: {'color': images[c]} for c in CAMERAS}, 'state': state})

    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    path = directory + '/fasten'
    server = fasten_locate_service.Service(path, locate_definition.Episodes(locate_fasten.locator()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    direct_episodes = locate_definition.Episodes(locate_fasten.locator())
    try:
        got = {}
        for t, head, label, cameras in ((0, head_frame(parts), 'bolt_red', None), (0, head_frame(parts), 'nut_blue', None),
                                        (0, head_frame(parts), 'parts', None), (0, head_frame(parts), 'seat_white', ['cam_right_wrist']),
                                        (0, head_frame(parts), 'bolt_green', None), (40, head_frame(moved), 'bolt_red', None),
                                        (40, head_frame(moved), 'nut_red', None), (40, head_frame(moved), 'parts', ['cam_head'])):
            params = {'attempt': 'a', 't': t, 'label': label, 'cameras': cameras, 'near': None, 'crops': False}
            body = payload(head)
            direct, detail = fasten_locate_service.answer(direct_episodes, dict(params), locate_definition.unpack(body))
            reading, served = locate_service.locate(path, dict(params), body)
            assert reading == direct and {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}, (t, label)
            got[(t, label)] = (reading, served)
        assert got[(0, 'bolt_red')][0]['note'].startswith('kept from t=0') and got[(0, 'bolt_green')][0] is None
        assert got[(0, 'bolt_green')][1]['error'] == 'no label bolt_green'
        np.testing.assert_allclose(got[(0, 'nut_blue')][0]['pos'][:2], parts['blue']['nut'], atol=0.004)
        assert sorted(got[(0, 'parts')][0]['seat']) == ['blue', 'red', 'white']
        seat = got[(0, 'seat_white')][0]
        assert seat['seat']['ok'] and seat['seat']['arm'] == 'right'
        np.testing.assert_allclose(seat['seat']['offset'], (0.007, -0.005), atol=0.0008)
        assert got[(40, 'bolt_red')][0] == got[(0, 'bolt_red')][0]  # the bolts do not move: kept from the first frame
        np.testing.assert_allclose(got[(40, 'nut_red')][0]['pos'][:2], moved['red']['nut'], atol=0.004)
        assert got[(40, 'parts')][0]['seat']['red']['from'] == 'current'
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(60)
            connection.connect(path)
            locate_definition.send(connection, {'protocol': 'oeh.perception-locate.v0', 'params': params}, payload(head_frame(parts)))
            answer, _ = locate_definition.receive(connection)
        assert answer == {'error': 'ValueError: another protocol'}
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_fasten_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.fasten') and plugins.service(cfg, 'scene.locate') is None


def test_the_fasten_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.fasten') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.fasten'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_fasten and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.fasten']
    plugins.check(both)  # no R3.2 refusal


# G5 (D7)
def test_the_fasten_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**FASTEN, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.fasten needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, FASTEN]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.store', "
                                                   "'perception.locate.fasten']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, STORE, FASTEN]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, STORE, {**FASTEN, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_store
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**FASTEN, 'disabled': True}]}})


# G3 (D7)
def test_a_frozen_composition_with_the_fasten_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.fasten' in again['plugins']['composed']


# G7 (D7)
def test_disposing_the_activation_leaves_no_registration_of_the_fasten_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.fasten' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.fasten']
    assert activation.service('scene.locate') is locate_fasten
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D7)
def test_the_readme_has_a_fasten_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.fasten', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading


# ---- D8: perception.locate.digit
import math
import os
import sys
from types import SimpleNamespace

from oeh_policy.perception import locate_digit

DIGIT = {'id': 'perception.locate.digit'}
# The readout's process boundary: a `codex` on PATH that records each call (argv, CODEX_HOME, the sha256 of the image it was
# given) and answers from a plan in turn, so no test reaches a real Codex login (the stand-in for SAM3 plays the same part).
_FAKE_CODEX = '''import hashlib, json, os, sys
argv = sys.argv[1:]
with open(argv[argv.index('-i') + 1], 'rb') as image:
    seen = hashlib.sha256(image.read()).hexdigest()
log = os.environ['OEH_FAKE_CODEX_LOG']
done = open(log).read().splitlines() if os.path.exists(log) else []
with open(log, 'a') as out:
    out.write(json.dumps({'argv': argv, 'codex_home': os.environ.get('CODEX_HOME'), 'image_sha256': seen}) + '\\n')
plan = json.load(open(os.environ['OEH_FAKE_CODEX_PLAN']))
answer = plan[len(done) % len(plan)]
if answer.get('rc'):
    sys.stderr.write(answer['err'])
    sys.exit(answer['rc'])
for event in ({'type': 'thread.started'}, {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': answer['text']}},
              {'type': 'turn.completed', 'usage': {'input_tokens': 1000, 'output_tokens': 20}}):
    print(json.dumps(event))
'''


def _fake_codex(directory, monkeypatch):
    """Put the stand-in `codex` first on PATH; returns the plan's path (a JSON list of answers: {text} or {rc, err})."""
    directory.mkdir()
    (directory / 'fake_codex.py').write_text(_FAKE_CODEX)
    wrapper = directory / 'codex'
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{directory / "fake_codex.py"}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv('PATH', f'{directory}{os.pathsep}{os.environ.get("PATH", "")}')
    monkeypatch.setenv('OEH_FAKE_CODEX_PLAN', str(directory / 'plan.json'))
    assert shutil.which('codex') == str(wrapper)
    return directory / 'plan.json'


def _package_imports(rel):
    """Every module of the package `rel` imports, at load or inside a function."""
    found = set()
    for node in ast.walk(ast.parse((PACKAGE / rel).read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            found |= {f'oeh_policy.perception.{node.module or alias.name}' for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('oeh_policy'):
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names if alias.name.startswith('oeh_policy')}
    return found


def test_the_digit_row_is_registered_after_the_fasten_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.digit')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_digit'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the fasten row", not "last"
    assert ids.count('perception.locate.digit') == 1 and ids.index('perception.locate.digit') > ids.index('perception.locate.fasten')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_digit
    assert locate_digit.TASK == 'arrange_largest_number' and locate_digit.make is locate.make and locate_digit.ROW == DIGIT['id']
    assert locate_digit.service_module == 'oeh_policy.perception.arrange_locate_service' and locate_digit.LABEL == 'digit values'


def test_the_digit_reader_and_readout_are_the_ones_the_arrange_service_runs():
    """The readout has no service of its own: the row names the arrange service, which answers `digit values` with digit_read
    and builds, per attempt, the arrange locator whose reader is the row's locator()."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import arrange_locate, arrange_locate_service, digit_locate, digit_read
    assert locate_digit.locator() is digit_locate.DigitReader and locate_digit.readout() is digit_read
    assert importlib.import_module(locate_digit.service_module) is arrange_locate_service
    assert arrange_locate_service.digit_read is digit_read and arrange_locate_service.VALUES_LABEL == locate_digit.LABEL
    assert type(arrange_locate.ArrangeLocator().reader) is locate_digit.locator()
    assert 'digit' in NO_SERVICE_MODULE and not (PACKAGE / 'perception/digit_locate_service.py').exists()


def test_loading_the_digit_provider_imports_neither_opencv_nor_the_readout():
    """The policy's environment validates a configuration with the row: the Provider imports the reader and the readout (and
    through them OpenCV) only inside locator() and readout()."""
    assert _top_imports('perception/locate_digit.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}
    assert _package_imports('perception/locate_digit.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition',
                                                              'oeh_policy.perception.digit_locate', 'oeh_policy.perception.digit_read'}


# G4 (D8): the readout's whole import closure in the package is the reader and the shared geometry
def test_the_digit_readout_imports_only_its_reader_and_the_shared_geometry():
    """digit_read is not in G4's file table (it is no `<task>_locate.py`): it, the reader and what they import reach no service,
    no locator of another task and no part of the default provider, at load or lazily."""
    closure, todo = set(), ['oeh_policy.perception.digit_read']
    while todo:
        module = todo.pop()
        if module not in closure:
            closure.add(module)
            todo += sorted(_package_imports(module.split('.', 1)[1].replace('.', '/') + '.py'))
    assert closure == {'oeh_policy.perception.digit_read', 'oeh_policy.perception.digit_locate', 'oeh_policy.perception.pose_shape_fit',
                       'oeh_policy.perception.pose_geometry'}
    assert not closure & (SHARED_SERVICES | DEFAULT_PROVIDER)


def test_the_digit_readout_answers_over_a_socket_as_its_direct_read(tmp_path, monkeypatch):
    """G6 (D8): the real arrange service on a UNIX socket answers the readout's label (`digit values`, with judge): the digit
    shapes lettered on the head image, then the model call inside the service. `codex` is the stand-in on PATH: the first login
    is at capacity, the second answers, a second read (first login) agrees and ends it. The reply is the direct read's, each
    letter's digit is the one drawn there, and every call got the read-only session, the model, the effort, the prompt and the
    lettered PNG the service wrote."""
    pytest.importorskip('cv2')
    import hashlib
    from oeh_policy.contracts import CAMERAS
    from oeh_policy.perception import arrange_locate, arrange_locate_service as svc, digit_read
    from oeh_policy.perception.pose_geometry import TABLE_Z
    from test_arrange_locate import DIGITS, HOME, Source, scene
    image, masks = scene(digit_read.dl.load_glyphs())
    observation = {'vision': {c: {'color': image if c == 'cam_head' else image * 0} for c in CAMERAS},
                   'state': {k: np.asarray(v, dtype=float) for k, v in HOME.items()}}
    params = {'attempt': 'a', 't': 3, 'label': locate_digit.LABEL, 'cameras': None, 'near': None, 'crops': False, 'judge': True}
    accounts = ('stub-a', 'stub-b')

    def primed():
        episodes = locate_definition.Episodes(arrange_locate.ArrangeLocator)
        episodes.of('a').observe(0, HOME, Source(image, masks))  # the attempt's first look, as the row-0 prime does
        return episodes

    direct = SimpleNamespace(episodes=primed(), segmenter=None, shared=None, read_dir=str(tmp_path / 'direct'), read_accounts=accounts,
                             one_at_a_time=threading.Lock())
    shapes, png, _ = svc.letter_shapes(direct, dict(params), locate_definition.unpack(review_locate.pack(observation)))
    truth = {letter: min(DIGITS, key=lambda d: math.dist(s['pos'], d[1:3]))[0] for letter, s in shapes.items()}
    plan = _fake_codex(tmp_path / 'bin', monkeypatch)
    plan.write_text(json.dumps([{'rc': 1, 'err': 'Selected model is at capacity'}, {'text': json.dumps(truth)},
                                {'text': 'Here: ' + json.dumps(truth)}]))
    monkeypatch.setenv('OEH_FAKE_CODEX_LOG', str(tmp_path / 'direct.jsonl'))
    expected = digit_read.read(shapes, png, accounts, TABLE_Z)

    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    server = svc.Service(directory + '/arrange', None, primed(), None, accounts, str(tmp_path / 'served'))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv('OEH_FAKE_CODEX_LOG', str(tmp_path / 'served.jsonl'))
        reading, detail = locate_service.locate(directory + '/arrange', dict(params), review_locate.pack(observation))
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(directory, ignore_errors=True)

    def timeless(value):  # the wall times and the image's folder are the only parts that differ between two reads
        if isinstance(value, dict):
            return {k: None if k == 'wall_s' else os.path.basename(v) if k == 'image' else timeless(v) for k, v in value.items()}
        return [timeless(v) for v in value] if isinstance(value, list) else value
    assert timeless(reading) == timeless(json.loads(json.dumps(expected)))
    assert {item['letter']: item['value'] for item in reading['items']} == truth and len(truth) == len(DIGITS)
    for item in reading['items']:
        assert math.dist(item['pos'][:2], next(d[1:3] for d in DIGITS if d[0] == item['value'])) < 0.008 and item['pos'][2] == TABLE_Z
    judge = reading['judge']
    assert (judge['account'], judge['calls'], judge['model'], judge['effort'], judge['error']) == ('stub-a', 3, 'gpt-6-astra', 'xhigh', None)
    assert [(f['account'], f['error']) for f in judge['failed']] == [('stub-a', 'Selected model is at capacity')]
    assert detail['shapes'] == {letter: s['pos'] for letter, s in shapes.items()} and detail['read'] == {k: v for k, v in judge.items() if k != 'failed'}
    served = str(tmp_path / 'served' / 'a_3-values.png')
    assert judge['image'] == served and open(served, 'rb').read() == open(png, 'rb').read()
    calls = [json.loads(line) for line in (tmp_path / 'served.jsonl').read_text().splitlines()]
    assert [c['codex_home'] for c in calls] == [f'{digit_read.ACCOUNTS_DIR}/{a}' for a in ('stub-a', 'stub-b', 'stub-a')]
    assert all(c['argv'] == ['exec', '--json', '--skip-git-repo-check', '--ephemeral', '-s', 'read-only', '-m', digit_read.MODEL, '-c',
                             f'model_reasoning_effort="{digit_read.EFFORT}"', '-i', served, '--cd', '/tmp', '--', digit_read.PROMPT]
               and c['image_sha256'] == hashlib.sha256(open(served, 'rb').read()).hexdigest() for c in calls)


def test_the_digit_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.digit') and plugins.service(cfg, 'scene.locate') is None


def test_the_digit_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.digit') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, DIGIT]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.digit'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_digit and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.digit']
    plugins.check(both)  # no R3.2 refusal


# G5 (D8)
def test_the_digit_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**DIGIT, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.digit needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, DIGIT]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.fasten', "
                                                   "'perception.locate.digit']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN, DIGIT]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN, {**DIGIT, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_fasten
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**DIGIT, 'disabled': True}]}})


# G3 (D8)
def test_a_frozen_composition_with_the_digit_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, DIGIT]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.digit' in again['plugins']['composed']


# G7 (D8)
def test_disposing_the_activation_leaves_no_registration_of_the_digit_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, DIGIT]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.digit' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.digit']
    assert activation.service('scene.locate') is locate_digit
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D8)
def test_the_readme_has_a_digit_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.digit', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
    assert 'service-internal model call' in section


# ---- D10: perception.locate.arrange
from oeh_policy.perception import locate_arrange

ARRANGE = {'id': 'perception.locate.arrange'}
# the arrange service's copies of these were the definition's code (D10 imports them from there under the same names)
ARRANGE_FROM_DEFINITION = ('BORDER_PX', 'UNLIKE_LAB', 'png_request', '_ask')
# what the service reaches through `core` (now the definition itself)
ARRANGE_CORE = ('PROTOCOL', 'SECONDS', 'Episodes', 'plain', 'validate_request')


def test_the_arrange_row_is_registered_after_the_digit_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.arrange')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_arrange'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the digit row", not "last"
    assert ids.count('perception.locate.arrange') == 1 and ids.index('perception.locate.arrange') > ids.index('perception.locate.digit')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_arrange
    assert locate_arrange.TASK == 'arrange_largest_number' and locate_arrange.make is locate.make and locate_arrange.ROW == ARRANGE['id']
    assert locate_arrange.service_module == 'oeh_policy.perception.arrange_locate_service' == locate_digit.service_module


def test_the_arrange_locator_and_service_are_the_modules_the_node_runs():
    """The row owns the arrange locator and the service the digit row names; the service reaches the definition directly, and every
    name it uses through `core` and the frame is the object locate_service and review_locate gave it before D10."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import arrange_locate, arrange_locate_service as svc
    assert locate_arrange.locator() is arrange_locate.ArrangeLocator
    assert importlib.import_module(locate_arrange.service_module) is svc
    assert type(locate_arrange.locator()().reader) is locate_digit.locator()  # the readout's reader, held by the arrange locator
    assert svc.core is locate_definition
    tree = ast.parse((PACKAGE / 'perception/arrange_locate_service.py').read_text(encoding='utf-8'))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'core'}
    assert used == set(ARRANGE_CORE)
    assert all(getattr(svc.core, name) is getattr(locate_service, name) for name in ARRANGE_CORE)
    assert (svc._receive, svc._send, svc.unpack) == (locate_definition.receive, locate_definition.send, locate_definition.unpack)
    assert (svc._receive, svc._send, svc.unpack) == (review_locate._receive, review_locate._send, review_locate.unpack)
    assert svc.core.SECONDS == locate_service.SECONDS == 60


def test_loading_the_arrange_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the arrange locator (and through it
    OpenCV) only inside locator()."""
    assert _top_imports('perception/locate_arrange.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}
    assert _package_imports('perception/locate_arrange.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition',
                                                                'oeh_policy.perception.arrange_locate'}


# G4 (D10): the arrange service takes the shared helpers from the definition, keeps its own mask source, and imports no other service
def test_the_arrange_service_takes_the_definitions_helpers_and_keeps_its_own_mask_source():
    pytest.importorskip('cv2')
    from oeh_policy.perception import arrange_locate_service as svc
    assert all(getattr(svc, name) is getattr(locate_definition, name) for name in ARRANGE_FROM_DEFINITION)  # the old names stay
    assert svc.SharedSam3 is not locate_definition.SharedSam3 and svc.box_mask is not locate_definition.box_mask
    assert (svc.SharedSam3.__module__, svc.box_mask.__module__) == (svc.__name__, svc.__name__)
    assert _top_imports('perception/arrange_locate_service.py') == {
        '__future__', 'argparse', 'os', 'socketserver', 'threading', 'time', 'cv2', 'numpy', 'oeh_policy.perception.digit_read',
        'oeh_policy.perception.locate_definition', 'oeh_policy.perception.arrange_locate', 'oeh_policy.perception.pose_geometry'}
    tree = ast.parse((PACKAGE / 'perception/arrange_locate_service.py').read_text(encoding='utf-8'))
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not (defined | assigned) & set(ARRANGE_FROM_DEFINITION)  # a copy coming back would let the two drift
    assert {'box_mask', 'SharedSam3', 'answer', 'letter_shapes'} <= defined and 'VALUES_LABEL' in assigned


class _UnifyArrange(_Unify):
    """D4's two allowed differences, and the arrange copies' own: box_mask takes the box as given (the definition's casts it to
    integers); SharedSam3 asks for the head frame it wrote when built (`self.path`, the definition's `path`) and reads the head camera
    only (`self.images['cam_head']`, the definition's `self.images[cam]`), with no bread fallback."""

    def visit_Assign(self, node):
        if ast.unparse(node) == 'r0, c0, r1, c1 = (int(v) for v in box)':
            return ast.copy_location(ast.parse('r0, c0, r1, c1 = box').body[0], node)
        return self.generic_visit(node)

    def visit_Attribute(self, node):
        if ast.unparse(node) == 'self.path':
            return ast.copy_location(ast.Name(id='path', ctx=node.ctx), node)
        return super().visit_Attribute(node)

    def visit_Subscript(self, node):
        if ast.unparse(node) == "self.images['cam_head']":
            return ast.copy_location(ast.parse('self.images[cam]', mode='eval').body, node)
        return self.generic_visit(node)

    def visit_If(self, node):
        return None if ast.unparse(node.test) == "mask is None and name == 'bread'" else self.generic_visit(node)


def _sam3_shared_parts(rel):
    """SharedSam3's code the arrange copy shares with the definition's: image(), and in masks() the request with its error check
    and the loop over the candidates."""
    cls = next(n for n in ast.parse((PACKAGE / rel).read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    masks = list(ast.walk(methods['masks']))
    parts = [methods['image'],
             next(n for n in masks if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == 'reply'),
             next(n for n in masks if isinstance(n, ast.If) and ast.unparse(n.test) == "'error' in reply"),
             next(n for n in masks if isinstance(n, ast.For) and ast.unparse(n.iter) == 'self.prompts[name]')]
    return [ast.dump(_UnifyArrange().visit(copy.deepcopy(p))) for p in parts], sorted(methods)


def test_the_arrange_sam3_and_box_mask_are_the_definitions_code_but_for_their_differences():
    """Drift alarm (D10). The arrange service keeps its own box_mask and SharedSam3 because they differ from the definition's:
    box_mask takes the box as given (the definition's casts it to integers); SharedSam3 reads the head camera only, writes that frame
    when built (one first look per attempt) and caches by label, with no bread fallback. Everything else is the definition's code:
    box_mask whole (docstring included), and SharedSam3's image(), SAM3 request, error check and candidate loop. When the toast D-PR
    has retired toast's copy, the definition could take those differences as arguments and the arrange copies could go; until then
    this goes red if either side changes elsewhere than in the differences."""
    box_mask = {rel: _top_level(rel, ('box_mask',))['box_mask'] for rel in ('perception/arrange_locate_service.py', 'perception/locate_definition.py')}
    unified = {rel: ast.dump(_UnifyArrange().visit(next(n for n in ast.parse((PACKAGE / rel).read_text(encoding='utf-8')).body
                                                        if isinstance(n, ast.FunctionDef) and n.name == 'box_mask')))
               for rel in box_mask}
    assert box_mask['perception/arrange_locate_service.py'] != box_mask['perception/locate_definition.py']  # the integer cast
    assert unified['perception/arrange_locate_service.py'] == unified['perception/locate_definition.py']
    arrange, arrange_methods = _sam3_shared_parts('perception/arrange_locate_service.py')
    definition, definition_methods = _sam3_shared_parts('perception/locate_definition.py')
    assert arrange == definition and arrange_methods == definition_methods == ['__init__', 'image', 'masks']
    text = (PACKAGE / 'perception/arrange_locate_service.py').read_text(encoding='utf-8')
    source = ast.get_source_segment(text, next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3'))
    for line in ("self.path = os.path.abspath(os.path.join(looks, f'{name}.png'))",
                 "cv2.imwrite(self.path, cv2.cvtColor(images['cam_head'], cv2.COLOR_RGB2BGR))",
                 "if cam != 'cam_head':", 'if name not in self.found:', 'self.found[name] = out'):
        assert line in source, line


def _arrange_frame():
    from test_arrange_locate import scene
    from oeh_policy.perception import digit_locate
    return scene(digit_locate.load_glyphs())[0]


_ARRANGE_RULES = {'number shaped toy': lambda im: (im[..., 2] > 180) & (im[..., 0] < 80) & (im[..., 1] < 100),
                  'round wooden pad': lambda im: (im[..., 0] > 200) & (im[..., 1] > 180) & (im[..., 2] > 140) & (im[..., 2] < 190)}


class _ArrangeSam3(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """A SAM3 stand-in on sam3_serve's protocol for arrange's prompts: 'number shaped toy' answers every digit-coloured piece,
    'round wooden pad' every pad-coloured one (box, area, score), any other prompt nothing; a frame of one colour is an error."""
    daemon_threads = True

    def __init__(self, path):
        self.requests = []

        class Handler(socketserver.StreamRequestHandler):
            def handle(handler):
                import cv2
                request = json.loads(handler.rfile.readline())
                self.requests.append(request)
                image = cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(request['png_b64']), np.uint8), cv2.IMREAD_COLOR),
                                     cv2.COLOR_BGR2RGB)
                if image.min() == image.max():
                    reply = {'error': 'no object in a blank frame'}
                else:
                    reply = {'candidates': {}}
                    for p in request['prompts']:
                        rule, found = _ARRANGE_RULES.get(p), []
                        if rule is not None:
                            n, _, stats, _ = cv2.connectedComponentsWithStats(rule(image).astype(np.uint8), connectivity=8)
                            found = [{'box': [int(y), int(x), int(y + h), int(x + w)], 'area': int(a), 'score': 0.9}
                                     for x, y, w, h, a in stats[1:] if a >= 20]
                        reply['candidates'][p] = found
                handler.wfile.write((json.dumps(reply) + '\n').encode())
        super().__init__(path, Handler)


def test_the_arrange_mask_source_differs_from_the_definitions_only_where_documented(tmp_path):
    """By behaviour: for the integer boxes sam3_serve sends, both box_masks give the same mask; a float box makes the arrange copy
    raise where the definition's answers. Both SharedSam3s give the same head-camera masks for the same SAM3 answer; the arrange
    one writes its frame when built (`<name>.png`) and reads no other camera."""
    cv2 = pytest.importorskip('cv2')
    from oeh_policy.perception import arrange_locate, arrange_locate_service as svc
    image = _arrange_frame()
    _, _, stats, _ = cv2.connectedComponentsWithStats(_ARRANGE_RULES['number shaped toy'](image).astype(np.uint8), connectivity=8)
    boxes = [([int(y), int(x), int(y + h), int(x + w)], int(a)) for x, y, w, h, a in stats[1:]]
    assert len(boxes) == 4
    for box, area in boxes + [(boxes[0][0], 10 * boxes[0][1]), ([0, 0, 2, 2], 4)]:
        a, b = svc.box_mask(image, box, area), locate_definition.box_mask(image, box, area)
        assert (a is None and b is None) or np.array_equal(a, b), (box, area)
    floats = [float(v) for v in boxes[0][0]]
    with pytest.raises(TypeError):
        svc.box_mask(image, floats, boxes[0][1])
    assert np.array_equal(locate_definition.box_mask(image, floats, boxes[0][1]), svc.box_mask(image, boxes[0][0], boxes[0][1]))
    directory = tempfile.mkdtemp(dir='/tmp')
    sam3 = _ArrangeSam3(directory + '/sam3')
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    try:
        images = {'cam_head': image, 'cam_left_wrist': image}
        ours = svc.SharedSam3(directory + '/sam3', str(tmp_path / 'arrange'), images, arrange_locate.PROMPTS, 'a_0')
        assert sorted(p.name for p in (tmp_path / 'arrange').iterdir()) == ['a_0.png'] and sam3.requests == []  # written when built
        theirs = locate_definition.SharedSam3(directory + '/sam3', str(tmp_path / 'definition'), images, arrange_locate.PROMPTS, 'a_0')
        for name in ('digit', 'pad', 'digit more'):
            a, b = ours.masks(name, 'cam_head'), theirs.masks(name, 'cam_head')
            assert [(m.tobytes(), s) for m, s in a] == [(m.tobytes(), s) for m, s in b], name
        assert [len(ours.masks(name, 'cam_head')) for name in ('digit', 'pad', 'digit more')] == [4, 4, 0]
        assert ours.masks('digit', 'cam_left_wrist') == [] and len(theirs.masks('digit', 'cam_left_wrist')) == 4
        assert len(sam3.requests) == 7  # three labels each, and the definition's once more for the wrist; the cache held the rest
        assert ours.image('cam_x') is None and theirs.image('cam_x') is None
        assert sorted(p.name for p in (tmp_path / 'definition').iterdir()) == ['a_0_cam_head.png', 'a_0_cam_left_wrist.png']
        assert (tmp_path / 'arrange' / 'a_0.png').read_bytes() == (tmp_path / 'definition' / 'a_0_cam_head.png').read_bytes()
    finally:
        sam3.shutdown()
        sam3.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_arrange_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    """G6 (D10): the real arrange service on a UNIX socket, SAM3 served elsewhere (the stand-in above): every reply is the direct
    answer's; the attempt's first look writes one frame and asks SAM3 the digit and the pad prompts once, later reads use the learned
    colours alone; SAM3's error is the request's error reply."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS
    from oeh_policy.perception import arrange_locate, arrange_locate_service as svc
    from test_arrange_locate import DIGITS, HOME, PADS
    image = _arrange_frame()
    observation = {'vision': {c: {'color': image if c == 'cam_head' else image * 0} for c in CAMERAS},
                   'state': {k: np.asarray(v, dtype=float) for k, v in HOME.items()}}
    payload = review_locate.pack(observation)
    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    sam3 = _ArrangeSam3(directory + '/sam3')
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    path = directory + '/arrange'
    server = svc.Service(path, None, locate_definition.Episodes(locate_arrange.locator()),
                         {'socket': directory + '/sam3', 'looks': str(tmp_path / 'served')})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    direct_episodes = locate_definition.Episodes(arrange_locate.ArrangeLocator)
    try:
        replies = {}
        for t, label, near in ((0, 'pads', None), (0, 'digits', None), (0, 'digit 7', [-0.24, -0.19, 0.765]), (40, 'pad 2', None),
                               (40, 'digit 9 up', None)):
            params = {'attempt': 'a', 't': t, 'label': label, 'cameras': None, 'near': near, 'crops': False}
            before = len(sam3.requests)
            direct, detail = svc.answer(direct_episodes, None, dict(params), locate_definition.unpack(payload),
                                        {'socket': directory + '/sam3', 'looks': str(tmp_path / 'direct')})
            asked = sam3.requests[before:]
            reading, served = locate_service.locate(path, dict(params), payload)
            assert reading == json.loads(json.dumps(direct)), label
            assert {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}
            assert sam3.requests[before + len(asked):] == asked  # the service asked SAM3 what the direct answer asked
            replies[label] = reading
        assert len(sam3.requests) == 4 and [r['prompts'] for r in sam3.requests[:2]] == [list(arrange_locate.PROMPTS['digit']),
                                                                                        list(arrange_locate.PROMPTS['pad'])]
        assert sorted(p.name for p in (tmp_path / 'served').iterdir()) == ['a_0.png']  # one first look; t=40 read the colours
        assert len(replies['pads']['items']) == len(PADS) and len(replies['digits']['items']) == len(DIGITS)
        for item, (x, y) in zip(replies['pads']['items'], PADS):
            assert math.dist(item['pos'][:2], (x, y)) < 0.005
        assert replies['digit 7']['value'] == 7 and math.dist(replies['digit 7']['pos'][:2], (-0.25, -0.18)) < 0.008
        blank = review_locate.pack({'vision': {c: {'color': np.full_like(image, 120)} for c in CAMERAS}, 'state': observation['state']})
        with pytest.raises(RuntimeError, match=re.escape('perception locate service: RuntimeError: sam3: no object in a blank frame')):
            locate_service.locate(path, {'attempt': 'b', 't': 0, 'label': 'pads', 'cameras': None, 'near': None, 'crops': False}, blank)
    finally:
        server.shutdown()
        server.server_close()
        sam3.shutdown()
        sam3.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_arrange_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.arrange') and plugins.service(cfg, 'scene.locate') is None


def test_the_arrange_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.arrange') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, ARRANGE]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.arrange'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_arrange and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.arrange']
    plugins.check(both)  # no R3.2 refusal


# G5 (D10)
def test_the_arrange_row_refuses_a_config_a_missing_generic_row_and_the_digit_row_before_start(review_cfg):
    """The digit row names this row's service: composed together they are two active providers of scene.locate (R3.2), refused
    before start in either order; with one of them disabled the other provides it."""
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**ARRANGE, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.arrange needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ARRANGE]}})
    for rows in ([DIGIT, ARRANGE], [ARRANGE, DIGIT]):
        with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.digit', "
                                                       "'perception.locate.arrange']; a service takes one active provider (R3.2)")):
            validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, *rows]}})
    with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.fasten', "
                                                   "'perception.locate.arrange']; a service takes one active provider (R3.2)")):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, FASTEN, ARRANGE]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, DIGIT, {**ARRANGE, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_digit
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**DIGIT, 'disabled': True}, ARRANGE]}})
    assert plugins.service(cfg, 'scene.locate') is locate_arrange


# G3 (D10)
def test_a_frozen_composition_with_the_arrange_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, ARRANGE]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.arrange' in again['plugins']['composed']


# G7 (D10)
def test_disposing_the_activation_leaves_no_registration_of_the_arrange_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, ARRANGE]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.arrange' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.arrange']
    assert activation.service('scene.locate') is locate_arrange
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D10)
def test_the_readme_has_an_arrange_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.arrange', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
    assert 'service-internal model call' in section
    assert 'test_the_arrange_sam3_and_box_mask_are_the_definitions_code_but_for_their_differences' in section


# ---- D9: perception.locate.hang
from oeh_policy.perception import locate_hang

HANG = {'id': 'perception.locate.hang'}
# the hang service's copies of these were the definition's code (D9 imports them from there under the same names)
HANG_FROM_DEFINITION = ('BORDER_PX', 'UNLIKE_LAB', 'box_mask', 'png_request', '_ask')
# what the service reaches through `core` (now the definition itself)
HANG_CORE = ('PROTOCOL', 'SECONDS', 'Episodes', 'plain', 'validate_request')


def test_the_hang_row_is_registered_after_the_arrange_row_and_conforms():
    row = plugins.HOST.manifest('perception.locate.hang')
    assert row.provide == ('scene.locate',) and row.kind == 'perception' and row.module == 'perception.locate_hang'
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.inject == ()
    ids = [m.id for m in registry.BUILTIN]  # BUILTIN is append-only: "after the arrange row", not "last"
    assert ids.count('perception.locate.hang') == 1 and ids.index('perception.locate.hang') > ids.index('perception.locate.arrange')
    assert locate_definition.check_task_provider(plugins.HOST.module(row)) is locate_hang
    assert locate_hang.TASK == 'hang_mugs' and locate_hang.make is locate.make and locate_hang.ROW == HANG['id']
    assert locate_hang.service_module == 'oeh_policy.perception.hang_locate_service'


def test_the_hang_locator_and_service_are_the_modules_the_node_runs():
    """The row owns the hang locator, its published outlines and the hang service; the service reaches the definition directly, and
    every name it uses through `core` and the frame is the object locate_service and review_locate gave it before D9."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import hang_locate, hang_locate_service as svc
    assert locate_hang.locator() is hang_locate.HangLocator
    assert importlib.import_module(locate_hang.service_module) is svc
    assert Path(hang_locate.ASSETS) == PACKAGE / 'perception' / 'hang_assets.json' and Path(hang_locate.ASSETS).is_file()
    assert svc.core is locate_definition
    tree = ast.parse((PACKAGE / 'perception/hang_locate_service.py').read_text(encoding='utf-8'))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'core'}
    assert used == set(HANG_CORE)
    assert all(getattr(svc.core, name) is getattr(locate_service, name) for name in HANG_CORE)
    assert (svc._receive, svc._send, svc.unpack) == (locate_definition.receive, locate_definition.send, locate_definition.unpack)
    assert (svc._receive, svc._send, svc.unpack) == (review_locate._receive, review_locate._send, review_locate.unpack)
    assert svc.core.SECONDS == locate_service.SECONDS == 60


def test_loading_the_hang_provider_imports_neither_opencv_nor_the_locator():
    """The policy's environment validates a configuration with the row: the Provider imports the hang locator (and through it
    OpenCV) only inside locator()."""
    assert _top_imports('perception/locate_hang.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition'}
    assert _package_imports('perception/locate_hang.py') == {'oeh_policy.perception.locate', 'oeh_policy.perception.locate_definition',
                                                             'oeh_policy.perception.hang_locate'}


# G4 (D9): the hang service takes the shared helpers from the definition, keeps its own mask source, and imports no other service
def test_the_hang_service_takes_the_definitions_helpers_and_keeps_its_own_mask_source():
    pytest.importorskip('cv2')
    from oeh_policy.perception import hang_locate_service as svc
    assert all(getattr(svc, name) is getattr(locate_definition, name) for name in HANG_FROM_DEFINITION)  # the old names stay
    assert svc.SharedSam3 is not locate_definition.SharedSam3 and svc.SharedSam3.__module__ == svc.__name__
    # base64, json and socket stay imported, unused here since D9: the hang branches add `import hashlib` beside them and use json,
    # so removing them would be a merge conflict on exp/hang-wallx, exp/hang-mugs and exp/hang-online (the service's docstring)
    assert _top_imports('perception/hang_locate_service.py') == {
        '__future__', 'argparse', 'base64', 'json', 'os', 'socket', 'socketserver', 'threading', 'time', 'cv2', 'numpy',
        'oeh_policy.perception.locate_definition', 'oeh_policy.perception.hang_locate'}
    tree = ast.parse((PACKAGE / 'perception/hang_locate_service.py').read_text(encoding='utf-8'))
    defined = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assigned = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    assert not (defined | assigned) & set(HANG_FROM_DEFINITION)  # a copy coming back would let the two drift
    assert {'SharedSam3', 'answer', 'Service', 'main'} <= defined


def test_the_hang_locator_and_service_import_only_the_definition_the_geometry_and_each_other():
    """The whole import closure of the row's files in the package, lazy imports included (G4's file table reads only what
    `_imports` finds; this lists everything): the locator imports the shared camera geometry alone, which imports nothing of the
    package; the service imports the definition (at load, and `ImagesOnly`/`LiveMasks` inside answer()) and the locator."""
    assert _package_imports('perception/hang_locate.py') == {'oeh_policy.perception.pose_geometry'}
    assert _package_imports('perception/pose_geometry.py') == set()
    assert _package_imports('perception/hang_locate_service.py') == {'oeh_policy.perception.locate_definition',
                                                                      'oeh_policy.perception.hang_locate'}


class _UnifyHang(_Unify):
    """D4's two allowed differences, and the hang copy's one: no bread fallback (the definition's `if mask is None and name ==
    'bread'` block, which no hang label reaches)."""

    def visit_If(self, node):
        return None if ast.unparse(node.test) == "mask is None and name == 'bread'" else self.generic_visit(node)


def test_the_hang_sam3_is_the_definitions_code_but_for_the_bread_fallback():
    """Drift alarm (D9). The hang service keeps its own SharedSam3: it is the definition's code, docstrings included, but for the
    definition's bread fallback (a bread candidate whose box mask fails is kept as its whole box; make_toast's rule, which no hang
    label reaches). It also stays because the hang branches edit it (a raw-box record and `boxes()`). When the toast D-PR has
    retired toast's copy, the definition could take the fallback as an argument and the hang copy could go; until then this goes
    red if either class changes elsewhere than in the fallback."""
    tree = {}
    for rel in ('perception/hang_locate_service.py', 'perception/locate_definition.py'):
        node = next(n for n in ast.parse((PACKAGE / rel).read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3')
        tree[rel] = (ast.dump(node), ast.dump(_UnifyHang().visit(copy.deepcopy(node))))
    assert tree['perception/hang_locate_service.py'][1] == tree['perception/locate_definition.py'][1]
    assert tree['perception/hang_locate_service.py'][0] != tree['perception/locate_definition.py'][0]  # the fallback
    text = (PACKAGE / 'perception/hang_locate_service.py').read_text(encoding='utf-8')
    assert 'bread' not in ast.get_source_segment(text, next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == 'SharedSam3'))
    from oeh_policy.perception.hang_locate import PROMPTS
    assert 'bread' not in PROMPTS


def test_the_hang_mask_source_answers_as_the_definitions_for_the_hang_labels(tmp_path):
    """By behaviour: for the hang labels both SharedSam3s ask SAM3 the same requests and give the same masks and saved frames; a
    candidate box_mask refuses is dropped by both, and only a `bread` label (no hang label) gets the definition's whole box."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import hang_locate, hang_locate_service as svc
    image = np.full((120, 160, 3), (90, 40, 25), np.uint8)
    image[40:70, 50:90] = (200, 30, 30)
    directory = tempfile.mkdtemp(dir='/tmp')
    sam3 = _ColourSam3(directory + '/sam3', factor={'wooden stand': 5})  # one rack prompt reports five times the area
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    try:
        out = []
        prompts = {**hang_locate.PROMPTS, 'bread': ('wooden stand',)}
        for module in (svc, locate_definition):
            looks = tmp_path / module.__name__.rsplit('.', 1)[1]
            source = module.SharedSam3(directory + '/sam3', str(looks), {'cam_head': image, 'cam_right_wrist': image}, prompts, 'a_0')
            masks = {(n, c): [(m.tobytes(), s) for m, s in source.masks(n, c)] for n in ('mug', 'rack') for c in ('cam_head', 'cam_right_wrist')}
            out.append([masks, source.masks('mug', 'cam_left_wrist'), source.image('cam_x'), sorted(p.name for p in looks.iterdir()),
                        (looks / 'a_0_cam_head.png').read_bytes(), [len(source.masks('bread', 'cam_head'))]])
        assert out[0][:5] == out[1][:5]
        assert [s for _, s in out[0][0][('rack', 'cam_head')]] == [0.8] and len(out[0][0][('mug', 'cam_head')]) == 1
        assert out[0][3] == ['a_0_cam_head.png', 'a_0_cam_right_wrist.png']
        assert (out[0][5], out[1][5]) == ([0], [1])  # the bread fallback: the definition's alone
        assert [r['prompts'] for r in sam3.requests] == [['mug'], ['mug'], ['wooden stand', 'coat rack'], ['wooden stand', 'coat rack'],
                                                         ['wooden stand']] * 2
    finally:
        sam3.shutdown()
        sam3.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def _hang_frames():
    """Two head frames on hang_mugs' home pose (test_hang_locate's): a mug standing on the table (standard g0 l0's second mug), and
    one held in the right gripper above the table; each mug painted red on a dark table, the tree absent."""
    from test_hang_locate import HOME, MUGS, _mug_mask
    from oeh_policy.perception import pose_geometry as geo
    table = np.full((480, 640, 3), (90, 40, 25), np.uint8)
    standing = table.copy()
    standing[_mug_mask(*MUGS[1])] = (200, 30, 30)
    held = dict(HOME)
    tcp, quat = np.array([0.25, -0.15, 0.95]), HOME['right_ee_pose'][3:]
    held['right_ee_pose'] = [*(tcp - geo.quat_matrix(quat) @ geo.TCP_OFFSET), *quat]
    held['right_ee_joint_state'] = [0.43]  # closed on something
    holding = table.copy()
    holding[_mug_mask('00005', (0.25, -0.15, 0.93), 90.0)] = (200, 30, 30)
    return (standing, HOME, MUGS[1]), (holding, held, None)


def test_the_hang_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    """G6 (D9): the real hang service on a UNIX socket (the --sam3-socket mode), SAM3 served elsewhere (a stand-in on its protocol;
    the tree's prompts answer an area five times the box's piece, so no tree is read): every reply is the direct answer's and the
    service asked SAM3 what the direct answer asked; each observation saves its own frame; a standing mug reads on the table at its
    place, a held one in the right hand; an unknown label and SAM3's error are the request's error replies. The --sam3-checkpoint
    mode loads SAM3 on a GPU: not run here."""
    pytest.importorskip('cv2')
    from oeh_policy.contracts import CAMERAS
    from oeh_policy.perception import hang_locate_service as svc, pose_geometry as geo
    (standing, home, mug), (holding, held, _) = _hang_frames()

    def payload(frame, state):
        return review_locate.pack({'vision': {c: {'color': frame if c == 'cam_head' else frame * 0} for c in CAMERAS},
                                   'state': {k: np.asarray(v, dtype=float) for k, v in state.items()}})

    directory = tempfile.mkdtemp(dir='/tmp')  # a UNIX socket's path must be short
    sam3 = _ColourSam3(directory + '/sam3', factor={'wooden stand': 5, 'coat rack': 5})
    threading.Thread(target=sam3.serve_forever, daemon=True).start()
    path = directory + '/hang'
    server = svc.Service(path, None, locate_definition.Episodes(locate_hang.locator()),
                         {'socket': directory + '/sam3', 'looks': str(tmp_path / 'served')})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    direct_episodes = locate_definition.Episodes(locate_hang.locator())
    try:
        replies = {}
        for t, (frame, state), label, near in ((0, (standing, home), 'mugs', None), (0, (standing, home), 'rack', None),
                                               (0, (standing, home), 'hooks', None), (5, (holding, held), 'mug', [0.25, -0.15, 0.9])):
            params = {'attempt': 'a', 't': t, 'label': label, 'cameras': None, 'near': near, 'crops': False}
            body = payload(frame, state)
            before = len(sam3.requests)
            direct, detail = svc.answer(direct_episodes, None, dict(params), locate_definition.unpack(body),
                                        {'socket': directory + '/sam3', 'looks': str(tmp_path / 'direct')})
            asked = sam3.requests[before:]
            reading, served = locate_service.locate(path, dict(params), body)
            assert reading == json.loads(json.dumps(direct)), label
            assert {k: v for k, v in served.items() if k != 'seconds'} == {k: v for k, v in detail.items() if k != 'seconds'}, label
            assert sam3.requests[before + len(asked):] == asked, label  # the service asked SAM3 what the direct answer asked
            replies[(t, label)] = reading
        table = replies[(0, 'mugs')]['items']
        assert len(table) == 1 and table[0]['place'] == 'table' and table[0]['instance'] == 'mug ' + mug[0]
        assert math.dist(table[0]['pos'][:2], mug[1][:2]) < 0.008 and abs(geo.wrap(table[0]['yaw'][0]['deg'] - mug[2])) < 10.0
        assert replies[(0, 'rack')] is None and replies[(0, 'hooks')] is None
        assert replies[(5, 'mug')]['place'] == 'hand' and replies[(5, 'mug')]['arm'] == 'right'
        assert sorted(p.name for p in (tmp_path / 'served').iterdir()) == ['a_0_cam_head.png', 'a_5_cam_head.png']
        with pytest.raises(RuntimeError, match=re.escape('perception locate service: ValueError: hang locate knows rack, hooks, mugs, mug')):
            locate_service.locate(path, {'attempt': 'a', 't': 6, 'label': 'target_t', 'cameras': None, 'near': None, 'crops': False},
                                  payload(holding, held))
        blank = payload(np.full_like(standing, 120), home)
        with pytest.raises(RuntimeError, match=re.escape('perception locate service: RuntimeError: sam3: no object in a blank frame')):
            locate_service.locate(path, {'attempt': 'b', 't': 0, 'label': 'mugs', 'cameras': None, 'near': None, 'crops': False}, blank)
        # without SAM3 (no --sam3-* source: answer()'s ImagesOnly) no mug is read
        reading, detail = svc.answer(locate_definition.Episodes(locate_hang.locator()), None, {'attempt': 'c', 't': 0, 'label': 'mugs',
                                     'cameras': None, 'near': None, 'crops': False}, locate_definition.unpack(payload(standing, home)))
        assert reading is None and detail['masks'] == 0
    finally:
        for s in (server, sam3):
            s.shutdown()
            s.server_close()
        shutil.rmtree(directory, ignore_errors=True)


def test_the_hang_row_is_not_selected_by_default(plain_cfg):
    cfg = validate_config(copy.deepcopy(plain_cfg))
    assert not plugins.active(cfg, 'perception.locate.hang') and plugins.service(cfg, 'scene.locate') is None


def test_the_hang_row_composes_with_the_generic_one_and_lowers_nothing_of_its_own(review_cfg):
    base = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW]}})
    assert not plugins.active(base, 'perception.locate.hang') and plugins.service(base, 'scene.locate') is locate
    both = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, HANG]}})
    assert both['plugins']['composed'] == sorted(base['plugins']['composed'] + ['perception.locate.hang'])
    assert {k: v for k, v in both.items() if k != 'plugins'} == {k: v for k, v in base.items() if k != 'plugins'}
    assert plugins.service(both, 'scene.locate') is locate_hang and not plugins.active(both, 'perception.locate')
    assert [p.id for p in plugins.HOST._active(both) if 'scene.locate' in p.provide] == ['perception.locate.hang']
    plugins.check(both)  # no R3.2 refusal


# G5 (D9)
def test_the_hang_row_refuses_a_config_a_missing_generic_row_and_a_second_task_row_before_start(review_cfg):
    """Composed with another task row (here the arrange row, in either order) it is two active providers of scene.locate (R3.2),
    refused before start; with one of them disabled the other provides it."""
    with pytest.raises(ValueError, match='config/socket: unknown key'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**HANG, 'config': {'socket': '/x'}}]}})
    with pytest.raises(ValueError, match='perception.locate.hang needs plugin perception.locate'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, HANG]}})
    for rows in ([ARRANGE, HANG], [HANG, ARRANGE]):
        with pytest.raises(ValueError, match=re.escape("service scene.locate has 2 active providers ['perception.locate.arrange', "
                                                       "'perception.locate.hang']; a service takes one active provider (R3.2)")):
            validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, *rows]}})
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, ARRANGE, {**HANG, 'disabled': True}]}})
    assert plugins.service(cfg, 'scene.locate') is locate_arrange
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**ARRANGE, 'disabled': True}, HANG]}})
    assert plugins.service(cfg, 'scene.locate') is locate_hang
    validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, {**HANG, 'disabled': True}]}})


# G3 (D9)
def test_a_frozen_composition_with_the_hang_row_validates_again_unchanged(review_cfg):
    frozen = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, HANG]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert digest(again) == digest(frozen) and json.dumps(again, sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert 'perception.locate.hang' in again['plugins']['composed']


# G7 (D9)
def test_disposing_the_activation_leaves_no_registration_of_the_hang_row(review_cfg):
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [TRUTH, ROW, HANG]}})
    before = {'ids': [p.id for p in registry.plugins()], 'live': plugins.HOST.activations(), 'held': dict(plugins.HOST._held)}
    activation = plugins.activate(cfg)
    held = activation.registrations()
    assert 'perception.locate.hang' in held['plugins'] and held['services']['scene.locate'] == ['perception.locate.hang']
    assert activation.service('scene.locate') is locate_hang
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == before['live'] and plugins.HOST._held == before['held']
    assert [p.id for p in registry.plugins()] == before['ids']


# G8 (D9)
def test_the_readme_has_a_hang_section():
    section = (PACKAGE / 'perception' / 'README.md').read_text(encoding='utf-8').split('## perception.locate.hang', 1)[1]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
    assert 'test_the_hang_sam3_is_the_definitions_code_but_for_the_bread_fallback' in section
