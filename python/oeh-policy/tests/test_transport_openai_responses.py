"""Plugin `decision.transport.openai_responses` (L5, E2): the second Provider of `decision.transport`, the OpenAI Responses
transport and the definition's DEFAULT. Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md, R3.2,
and the default dispatch (a teacher block naming no transport, or one the registry does not have)."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import plugins, teacher
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import openai_responses, transport_service as transport
from oeh_policy.plugins import registry
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'decision.transport.openai_responses'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}

# Its entry in the definition's LEGACY table on the trunk 3fcf88899, before this row replaced it.
TRUNK_LEGACY_CAPABILITIES = {
    'method': 'teacher_responses', 'credential': 'api_key_file', 'default_base_url': None, 'requires_base_url': False,
    'effort_scale': 'openai', 'billed_per_token': True, 'brain_channel': False, 'token_budget': True, 'bounded_input': True,
    'exact_replay_retry': False, 'pending_image_packets': False, 'unbounded_timeout': False, 'prestart': False,
    'thread_history': False}


@pytest.fixture
def default_cfg(config, tmp_path):
    """A review configuration whose teacher block names no transport: the default one (review_config's)."""
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    assert 'api' not in cfg['review']['teacher']
    return cfg


@pytest.fixture
def responses_cfg(default_cfg):
    cfg = copy.deepcopy(default_cfg)
    cfg['review']['teacher']['api'] = 'openai_responses'
    return cfg


# --- the row and the registry

def test_the_row_follows_the_codex_row_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == ('decision.transport',) and row.kind == 'method' and row.inject == ()
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('decision.transport.codex_app_server')  # appended after E1's row (append-only)
    assert transport.check_provider(plugins.HOST.module(row), 'openai_responses') is openai_responses


def test_its_capabilities_are_its_former_legacy_entry_and_it_left_the_table():
    assert openai_responses.CAPABILITIES == TRUNK_LEGACY_CAPABILITIES
    assert list(openai_responses.CAPABILITIES) == list(transport.CAPABILITY_KEYS)
    assert not hasattr(transport, 'LEGACY')  # E5 moved the last LEGACY transport into a row; the table is gone
    assert transport.provider(plugins.HOST, 'openai_responses') is openai_responses
    assert transport.capabilities(plugins.HOST, 'openai_responses') == TRUNK_LEGACY_CAPABILITIES


def test_the_default_transport_is_this_row():
    assert transport.DEFAULT == openai_responses.NAME
    assert transport.DEFAULT in transport.registered(plugins.HOST)
    from oeh_policy.contracts import TEACHER_DEFAULTS
    assert TEACHER_DEFAULTS['api'] == transport.DEFAULT
    for api in (None, 'unknown_api', ['openai_responses'], {'api': 1}):
        assert transport.dispatched(plugins.HOST, api) == 'openai_responses'
        assert transport.provider(plugins.HOST, transport.dispatched(plugins.HOST, api)) is openai_responses
        assert transport.method(plugins.HOST, api) == 'teacher_responses'


# --- dispatch: make_client / make_conversation build what the default branch built

def _block(tmp_path, **extra):
    key = tmp_path / 'key.env'
    key.write_text('OPENAI_API_KEY=fixture-not-a-key\n')
    return {'model': 'm', 'reasoning_effort': 'high', 'api_key_file': str(key), 'base_url': 'https://example.invalid/v1',
            **extra}


@pytest.mark.parametrize('api', ['openai_responses', None, 'unknown_api'])
def test_the_responses_and_the_default_dispatch_build_the_responses_transport(api, tmp_path):
    block = _block(tmp_path, **({} if api is None else {'api': api}))
    runtime = make_runtime(tmp_path)
    client = teacher.make_client(block, runtime)
    assert type(client) is teacher.ResponsesClient and client.base == 'https://example.invalid/v1'
    conversation = teacher.make_conversation(block, 'ep', 'the prompt', None, 3)
    assert type(conversation) is teacher.Conversation
    assert conversation.items == [{'role': 'developer', 'content': 'the prompt'}]
    assert conversation.cache_key == 'oeh-review-ep'


def test_a_registry_without_the_default_row_fails_loudly(monkeypatch, tmp_path):
    """Only a registry missing the default transport's row gets past the Provider lookup: an error, never None."""
    monkeypatch.setattr(transport, 'provider', lambda host, api: None)
    with pytest.raises(LookupError, match="no decision.transport provider builds review.teacher.api None: the registry has "
                                          "no row for the default transport openai_responses"):
        teacher.make_client(_block(tmp_path), make_runtime(tmp_path))
    with pytest.raises(LookupError, match="review.teacher.api 'nope'"):
        teacher.make_conversation({**_block(tmp_path), 'api': 'nope'}, 'ep', 'p')


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_untouched(default_cfg, responses_cfg):
    for given in (default_cfg, responses_cfg):
        before = json.dumps(given, sort_keys=True)
        cfg = validate_config(copy.deepcopy(given))
        assert json.dumps(given, sort_keys=True) == before and 'plugins' not in cfg
        assert cfg['review']['teacher']['api'] == 'openai_responses'  # validate_review writes the default
        # the flat key makes the transport active, row or not, as it does for codex_app_server
        assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, 'decision.transport') is openai_responses
    # spelling the default out changes nothing
    assert encoded(validate_config(copy.deepcopy(default_cfg))) == encoded(validate_config(copy.deepcopy(responses_cfg)))


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(responses_cfg):
    plain = validate_config(copy.deepcopy(responses_cfg))
    rowed = validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, 'decision.transport') is openai_responses


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(responses_cfg):
    frozen = validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.decision.openai_responses'
# (file relative to the package, imported module) -> why the Provider imports outside the definition, and when it stops
PROVIDER_IMPORTS = {
    ('decision/openai_responses.py', 'oeh_policy.teacher'):
        'ResponsesClient and Conversation stay in teacher.py, inside source_sha256 and identity_files (R7.6 rule 5); lazy, '
        'inside client/conversation; they move with the recursive identity key (protocol open question 4)',
}


def test_no_module_imports_the_provider_the_host_resolves_it():
    importers = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if PROVIDER in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')):
            importers.add(rel)
    assert importers == set()


def test_the_provider_imports_the_definition_at_top_level_and_the_transport_lazily():
    path = PACKAGE / 'decision' / 'openai_responses.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(n.level, n.module) for n in top] == [(1, 'transport_service')]
    lazy = sorted((fn.name, n.level, n.module, tuple(a.name for a in n.names))
                  for fn in tree.body if isinstance(fn, ast.FunctionDef) for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    assert lazy == [('client', 2, 'teacher', ('ResponsesClient',)), ('conversation', 2, 'teacher', ('Conversation',))]
    found = {('decision/openai_responses.py', 'oeh_policy.' + module) for _, _, module, _ in lazy}
    assert found == set(PROVIDER_IMPORTS) and all(PROVIDER_IMPORTS.values())


# --- G5

def test_an_unknown_row_is_refused_before_start(responses_cfg):
    with pytest.raises(ValueError, match='unknown plugin decision.transport.responses'):
        validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [{'id': 'decision.transport.responses'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(responses_cfg):
    with pytest.raises(ValueError, match=r'plugin decision\.transport\.openai_responses: config/model: unknown key'):
        validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [{**ROW, 'config': {'model': 'x'}}]}})
    off = validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == []


def test_a_row_naming_a_transport_the_flat_key_does_not_select_is_refused(default_cfg, responses_cfg, tmp_path):
    codex = copy.deepcopy(responses_cfg)
    codex['review']['teacher'] = {**codex['review']['teacher'], 'api': 'codex_app_server'}
    with pytest.raises(ValueError, match=r"plugin decision.transport.openai_responses records .* review.teacher.api is "
                                         r"'codex_app_server'"):
        validate_config({**codex, 'plugins': {'rows': [ROW]}})
    # the default transport's row asks for the flat key spelled out: the row validator runs before validate_review writes it
    with pytest.raises(ValueError, match="review.teacher.api is None: set review.teacher.api to 'openai_responses'"):
        validate_config({**copy.deepcopy(default_cfg), 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(responses_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match='decision.transport.codex_app_server records'):
        validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW, {'id': 'decision.transport.codex_app_server'}]}})


# --- R3.2 (A3): one active provider at most, with two rows registered

def test_each_transport_name_has_one_active_row_at_most(responses_cfg):
    host = plugins.HOST
    rows = transport.registered(host)
    assert list(rows)[:2] == ['codex_app_server', 'openai_responses']  # later rows (E3-E5) follow
    for api in (*transport.names(host), None, 'unknown_api'):
        cfg = copy.deepcopy(responses_cfg)
        if api is None:
            cfg['review']['teacher'].pop('api')
        else:
            cfg['review']['teacher']['api'] = api
        active = [row.id for row in host.providers(transport.SERVICE) if host.active(cfg, row.id)]
        assert active == ([transport.ROW_PREFIX + api] if api in rows else []), api
        host.check(cfg)
    composed = validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW]}})
    services = plugins.explain(composed)['services'][transport.SERVICE]
    assert services == {'active': [ROW_ID], 'registered': [transport.ROW_PREFIX + name for name in rows]}
    assert services['registered'][:2] == ['decision.transport.codex_app_server', ROW_ID]


# --- G6: the host loads a frozen configuration; the model-visible bytes are the trunk's

# On the trunk 3fcf88899, with _responses_bytes below run on the same inputs: the sha256 of the conversation body after one
# packet (make_conversation), and of the first request body TeacherBrain sends (prompt, tool and packet).
TRUNK_CONVERSATION_BODY_SHA256 = "d291c34e526165cc758efa72e13970417a5662234ecd954357534f67def01541"
TRUNK_FIRST_CALL_BODY_SHA256 = "3199ac87224ce8128caf2727891fe96d779dccc74cff21b4039d127362fe7dc1"


async def _responses_bytes(teacher_block, tmp_path):
    runtime = make_runtime(tmp_path / 'built')
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    built = teacher.TeacherBrain(runtime)  # no client: make_client builds it through the registry
    assert type(built.client) is teacher.ResponsesClient and type(built.conversation) is teacher.Conversation
    conversation = teacher.make_conversation(runtime.cfg['review']['teacher'], 'ep', 'the prompt', None, 3)
    conversation.add_packet('{"student_proposal": 1}', [IMAGE] * 3, teacher.FIRST_INTRO)
    called = make_runtime(tmp_path / 'called')
    called.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(called, client=client)
    await brain._call(packet())
    methods = [payload['method'] for kind, payload in called.events if kind == 'model_call']
    return (hashlib.sha256(encoded(conversation.body())).hexdigest(), hashlib.sha256(encoded(client.bodies[0])).hexdigest(),
            methods)


@pytest.mark.parametrize('spelled', [True, False])
async def test_model_visible_responses_bytes_through_the_host_are_the_trunks(spelled, default_cfg, responses_cfg, tmp_path):
    given = {**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW]}} if spelled else copy.deepcopy(default_cfg)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, 'decision.transport') is openai_responses
    conversation, first_call, methods = await _responses_bytes(cfg['review']['teacher'], tmp_path)
    assert (conversation, first_call) == (TRUNK_CONVERSATION_BODY_SHA256, TRUNK_FIRST_CALL_BODY_SHA256)
    assert methods == ['teacher_responses']


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(responses_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(responses_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service('decision.transport') is openai_responses
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services']['decision.transport']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service('decision.transport')


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## decision.transport.openai_responses', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
