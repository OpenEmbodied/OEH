"""Plugin `decision.transport.anthropic_messages` (L5, E3): the third Provider of `decision.transport`, the Anthropic Messages
transport. Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md, and R3.2."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import plugins, teacher
from oeh_policy.anthropic_teacher import AnthropicConversation
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import anthropic_messages, transport_service as transport
from oeh_policy.plugins import registry
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'decision.transport.anthropic_messages'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}

# Its entry in the definition's LEGACY table on the trunk b430249da, before this row replaced it.
TRUNK_LEGACY_CAPABILITIES = {
    'method': 'teacher_anthropic', 'credential': 'api_key_file', 'default_base_url': 'https://api.anthropic.com',
    'requires_base_url': False, 'effort_scale': 'anthropic', 'billed_per_token': True, 'brain_channel': False,
    'token_budget': False, 'bounded_input': False, 'exact_replay_retry': False, 'pending_image_packets': False,
    'unbounded_timeout': False, 'prestart': False, 'thread_history': False}


@pytest.fixture
def anthropic_cfg(config, tmp_path):
    """A review configuration whose teacher talks over the Messages API, with no base_url of its own (validate_review writes
    the transport's default)."""
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    cfg['review']['teacher']['api'] = 'anthropic_messages'
    cfg['review']['teacher'].pop('base_url')
    return cfg


# --- the row and the registry

def test_the_row_follows_the_earlier_transport_rows_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == ('decision.transport',) and row.kind == 'method' and row.inject == ()
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('decision.transport.openai_responses')  # appended after E2's row (append-only)
    assert transport.check_provider(plugins.HOST.module(row), 'anthropic_messages') is anthropic_messages


def test_its_capabilities_are_its_former_legacy_entry_and_it_left_the_table():
    assert anthropic_messages.CAPABILITIES == TRUNK_LEGACY_CAPABILITIES
    assert list(anthropic_messages.CAPABILITIES) == list(transport.CAPABILITY_KEYS)
    assert not hasattr(transport, 'LEGACY')  # E4 moved claude_code, E5 openai_chat; the table is gone
    assert transport.provider(plugins.HOST, 'anthropic_messages') is anthropic_messages
    assert transport.capabilities(plugins.HOST, 'anthropic_messages') == TRUNK_LEGACY_CAPABILITIES
    assert transport.dispatched(plugins.HOST, 'anthropic_messages') == 'anthropic_messages'
    assert transport.method(plugins.HOST, 'anthropic_messages') == 'teacher_anthropic'


def test_the_registry_order_and_so_every_old_table_are_unchanged():
    # the row is appended after the two earlier rows, and anthropic_messages was LEGACY's first entry: names() keeps its order
    assert transport.names(plugins.HOST) == ('codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code',
                                             'openai_chat', 'dsh')
    from oeh_policy import contracts
    assert contracts.TEACHER_BASE_URLS == {'anthropic_messages': 'https://api.anthropic.com'}
    assert contracts.CLAUDE_APIS == {'anthropic_messages', 'claude_code'}
    assert teacher.TEACHER_METHODS['anthropic_messages'] == 'teacher_anthropic'


# --- dispatch: make_client / make_conversation build what the anthropic_messages branches built

def _block(tmp_path, **extra):
    key = tmp_path / 'anthropic.env'
    key.write_text('ANTHROPIC_API_KEY=fixture-not-a-key\n')
    return {'api': 'anthropic_messages', 'model': 'm', 'reasoning_effort': 'high', 'api_key_file': str(key),
            'base_url': 'https://example.invalid', 'request_timeout_s': 10, **extra}


def test_make_conversation_builds_the_anthropic_conversation(tmp_path):
    conversation = teacher.make_conversation(_block(tmp_path), 'ep', 'the prompt', None, 3)
    assert type(conversation) is AnthropicConversation
    assert conversation.system == 'the prompt' and conversation.items == [] and conversation.cache_key == 'oeh-review-ep'


def test_make_client_builds_the_anthropic_client(tmp_path):
    pytest.importorskip('anthropic')  # the transport's SDK (oeh-policy[anthropic]), imported by the client
    from oeh_policy.anthropic_teacher import AnthropicClient
    client = teacher.make_client(_block(tmp_path), make_runtime(tmp_path, api='anthropic_messages'))
    assert type(client) is AnthropicClient and str(client._client.base_url).rstrip('/') == 'https://example.invalid'
    assert not (tmp_path / 'teacher').exists()  # unlike claude_code, nothing is written under the episode's output


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_untouched(anthropic_cfg):
    before = json.dumps(anthropic_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(anthropic_cfg))
    assert json.dumps(anthropic_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert cfg['review']['teacher']['base_url'] == 'https://api.anthropic.com'  # the capability's default, as before
    # the flat key makes the transport active, row or not, as it does for the other transport rows
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, 'decision.transport') is anthropic_messages


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(anthropic_cfg):
    plain = validate_config(copy.deepcopy(anthropic_cfg))
    rowed = validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, 'decision.transport') is anthropic_messages


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(anthropic_cfg):
    frozen = validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.decision.anthropic_messages'
TRANSPORT_MODULE = 'oeh_policy.anthropic_teacher'
# (file relative to the package, imported module) -> why the Provider imports outside the definition, and when it stops
PROVIDER_IMPORTS = {
    ('decision/anthropic_messages.py', TRANSPORT_MODULE):
        'AnthropicClient and AnthropicConversation stay in anthropic_teacher.py, inside source_sha256 and identity_files '
        '(R7.6 rule 5); lazy, inside client/conversation; they move with the recursive identity key (protocol open question 4)',
}


def _importers(module):
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if module in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')):
            found.add(rel)
    return found


def test_no_module_imports_the_provider_the_host_resolves_it():
    assert _importers(PROVIDER) == set()


def test_the_transport_module_is_imported_by_its_provider_only():
    # teacher.py's two anthropic_messages branches were its importers; the Consumers now reach it through the registry
    assert _importers(TRANSPORT_MODULE) == {rel for rel, _ in PROVIDER_IMPORTS}
    for consumer in ('teacher.py', 'contracts.py'):
        assert TRANSPORT_MODULE not in _imports(PACKAGE / consumer, 'oeh_policy.' + consumer[:-3])


def test_the_provider_imports_the_definition_at_top_level_and_the_transport_lazily():
    path = PACKAGE / 'decision' / 'anthropic_messages.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(n.level, n.module) for n in top] == [(1, 'transport_service')]
    lazy = sorted((fn.name, n.level, n.module, tuple(a.name for a in n.names))
                  for fn in tree.body if isinstance(fn, ast.FunctionDef) for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    assert lazy == [('client', 2, 'anthropic_teacher', ('AnthropicClient',)),
                    ('conversation', 2, 'anthropic_teacher', ('AnthropicConversation',))]
    found = {('decision/anthropic_messages.py', 'oeh_policy.' + module) for _, _, module, _ in lazy}
    assert found == set(PROVIDER_IMPORTS) and all(PROVIDER_IMPORTS.values())


# --- G5

def test_an_unknown_row_is_refused_before_start(anthropic_cfg):
    with pytest.raises(ValueError, match='unknown plugin decision.transport.anthropic'):
        validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [{'id': 'decision.transport.anthropic'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(anthropic_cfg):
    with pytest.raises(ValueError, match=r'plugin decision\.transport\.anthropic_messages: config/model: unknown key'):
        validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [{**ROW, 'config': {'model': 'x'}}]}})
    off = validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == []


def test_a_row_naming_a_transport_the_flat_key_does_not_select_is_refused(anthropic_cfg):
    responses = copy.deepcopy(anthropic_cfg)
    responses['review']['teacher']['api'] = 'openai_responses'
    with pytest.raises(ValueError, match=r"plugin decision.transport.anthropic_messages records .* review.teacher.api is "
                                         r"'openai_responses': set review.teacher.api to 'anthropic_messages' or drop the row"):
        validate_config({**responses, 'plugins': {'rows': [ROW]}})
    absent = copy.deepcopy(anthropic_cfg)
    absent['review']['teacher'].pop('api')
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**absent, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(anthropic_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match='decision.transport.openai_responses records'):
        validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW, {'id': 'decision.transport.openai_responses'}]}})


# --- R3.2 (A3): one active provider at most, with three rows registered

def test_each_transport_name_has_one_active_row_at_most(anthropic_cfg):
    host = plugins.HOST
    rows = transport.registered(host)
    assert list(rows)[:3] == ['codex_app_server', 'openai_responses', 'anthropic_messages']
    for api in (*transport.names(host), None, 'unknown_api'):
        cfg = copy.deepcopy(anthropic_cfg)
        if api is None:
            cfg['review']['teacher'].pop('api')
        else:
            cfg['review']['teacher']['api'] = api
        active = [row.id for row in host.providers(transport.SERVICE) if host.active(cfg, row.id)]
        assert active == ([transport.ROW_PREFIX + api] if api in rows else []), api
        host.check(cfg)
    composed = validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW]}})
    services = plugins.explain(composed)['services'][transport.SERVICE]
    assert services == {'active': [ROW_ID], 'registered': [transport.ROW_PREFIX + name for name in rows]}


# --- G6: the host loads a frozen configuration; the model-visible bytes are the trunk's

# On the trunk b430249da and on 5683d1da9 (no row; the anthropic_messages branches of make_client / make_conversation), with
# _anthropic_bytes below run on the same inputs: the sha256 of the conversation body after one packet (make_conversation),
# and of the first request body TeacherBrain sends (system prompt, tool and packet).
TRUNK_CONVERSATION_BODY_SHA256 = "f562f2183e930c6a934ecc719c4ea0ba67411700213ec4b88a9c5e700e6765c8"
TRUNK_FIRST_CALL_BODY_SHA256 = "e64fc727d422eb9e99f316bea8ae80d7b5c4982194b43d69e86946f5453af852"


async def _anthropic_bytes(teacher_block, tmp_path):
    runtime = make_runtime(tmp_path / 'built', api='anthropic_messages')
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    built = teacher.TeacherBrain(runtime)  # no client: make_client builds it through the registry
    from oeh_policy.anthropic_teacher import AnthropicClient
    assert type(built.client) is AnthropicClient and type(built.conversation) is AnthropicConversation
    assert str(built.client._client.base_url).rstrip('/') == 'https://api.anthropic.com'
    built.client.closed.set()
    conversation = teacher.make_conversation(runtime.cfg['review']['teacher'], 'ep', 'the prompt', None, 3)
    conversation.add_packet('{"student_proposal": 1}', [IMAGE] * 3, teacher.FIRST_INTRO)
    called = make_runtime(tmp_path / 'called', api='anthropic_messages')
    called.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(called, client=client)
    await brain._call(packet())
    methods = [payload['method'] for kind, payload in called.events if kind == 'model_call']
    return (hashlib.sha256(encoded(conversation.body())).hexdigest(), hashlib.sha256(encoded(client.bodies[0])).hexdigest(),
            methods)


@pytest.mark.parametrize('rowed', [True, False])
async def test_model_visible_anthropic_bytes_through_the_host_are_the_trunks(rowed, anthropic_cfg, tmp_path):
    pytest.importorskip('anthropic')  # TeacherBrain builds the client, which imports the SDK
    given = {**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW]}} if rowed else copy.deepcopy(anthropic_cfg)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, 'decision.transport') is anthropic_messages
    conversation, first_call, methods = await _anthropic_bytes(cfg['review']['teacher'], tmp_path)
    assert (conversation, first_call) == (TRUNK_CONVERSATION_BODY_SHA256, TRUNK_FIRST_CALL_BODY_SHA256)
    assert methods == ['teacher_anthropic']


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(anthropic_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(anthropic_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service('decision.transport') is anthropic_messages
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services']['decision.transport']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service('decision.transport')


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## decision.transport.anthropic_messages', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
