"""Plugin `decision.transport.openai_chat` (L5, E5): the fifth and last Provider of `decision.transport`, any OpenAI-compatible
Chat Completions endpoint. With it every transport is a row: the definition's LEGACY table and teacher.py's fallback branches
are gone. Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md, and R3.2."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import contracts, plugins, teacher
from oeh_policy.chat_teacher import ChatClient, ChatConversation, chat_tool
from oeh_policy.contracts import encoded, validate_config, validate_review
from oeh_policy.decision import openai_chat, transport_service as transport
from oeh_policy.plugins import registry
from oeh_policy.review import tool_spec
from test_review_mode import KEY, review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'decision.transport.openai_chat'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}
URL = 'http://127.0.0.1:9/v1'

# Its entry in the definition's LEGACY table on the trunk 678ed757f, before this row replaced it (and the table went):
# _legacy("teacher_chat", "api_key_file", requires_base_url=True).
TRUNK_LEGACY_CAPABILITIES = {
    'method': 'teacher_chat', 'credential': 'api_key_file', 'default_base_url': None,
    'requires_base_url': True, 'effort_scale': 'openai', 'billed_per_token': True, 'brain_channel': False,
    'token_budget': False, 'bounded_input': False, 'exact_replay_retry': False, 'pending_image_packets': False,
    'unbounded_timeout': False, 'prestart': False, 'thread_history': False}


@pytest.fixture
def chat_cfg(config, tmp_path):
    """A review configuration whose teacher talks over a Chat Completions endpoint: the key file, the endpoint's base_url
    (required: the transport has no default) and prices (billed per token)."""
    cfg = review_config(config, tmp_path, URL)
    cfg['review']['teacher']['api'] = 'openai_chat'
    return cfg


# --- the row and the registry

def test_the_row_follows_the_earlier_transport_rows_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == ('decision.transport',) and row.kind == 'method' and row.inject == ()
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('decision.transport.claude_code')  # appended after E4's row (append-only)
    assert transport.check_provider(plugins.HOST.module(row), 'openai_chat') is openai_chat


def test_its_capabilities_are_its_former_legacy_entry_and_the_table_is_gone():
    assert openai_chat.CAPABILITIES == TRUNK_LEGACY_CAPABILITIES
    assert list(openai_chat.CAPABILITIES) == list(transport.CAPABILITY_KEYS)
    assert not hasattr(transport, 'LEGACY') and not hasattr(transport, '_legacy')  # the last entry left: no fallback
    assert transport.provider(plugins.HOST, 'openai_chat') is openai_chat
    assert transport.capabilities(plugins.HOST, 'openai_chat') == TRUNK_LEGACY_CAPABILITIES
    assert transport.dispatched(plugins.HOST, 'openai_chat') == 'openai_chat'
    assert transport.method(plugins.HOST, 'openai_chat') == 'teacher_chat'


def test_the_registry_order_and_so_every_old_table_are_unchanged():
    # the row is appended after the four earlier rows, and openai_chat was LEGACY's last entry: names() keeps its order
    assert transport.names(plugins.HOST) == ('codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code',
                                             'openai_chat', 'dsh')
    assert list(transport.registered(plugins.HOST)) == list(transport.names(plugins.HOST))
    assert list(contracts.TEACHER_CREDENTIALS) == list(transport.names(plugins.HOST))
    assert list(teacher.TEACHER_METHODS) == ['codex_app_server', 'anthropic_messages', 'claude_code', 'openai_chat', 'dsh']
    assert contracts.TEACHER_CREDENTIALS['openai_chat'] == 'api_key_file'
    assert 'openai_chat' in contracts.PAID_TEACHER_APIS and 'openai_chat' not in contracts.TEACHER_BASE_URLS
    assert set(transport.having(plugins.HOST, 'requires_base_url')) == {'openai_chat'}
    assert teacher.TEACHER_METHODS['openai_chat'] == 'teacher_chat'


def test_a_name_the_registry_does_not_have_reads_as_unknown_and_an_unhashable_one_raises_as_before():
    for api in ('nope', None, 3):
        assert transport.capabilities(plugins.HOST, api) == transport.UNKNOWN
    # the old lookup was a dict's (LEGACY.get, and before E1 the tables'): the same TypeError, word for word, on any Python
    for api in (['openai_chat'], {'api': 1}):
        with pytest.raises(TypeError) as dict_lookup:
            {}.get(api)
        with pytest.raises(TypeError) as looked_up:
            transport.capabilities(plugins.HOST, api)
        assert str(looked_up.value) == str(dict_lookup.value)


# --- dispatch: make_client / make_conversation build what the openai_chat branches built

def _block(tmp_path, **extra):
    key = tmp_path / 'chat.env'
    key.write_text(f'OPENAI_API_KEY={KEY}\n')
    return {'api': 'openai_chat', 'model': 'm', 'reasoning_effort': 'high', 'api_key_file': str(key),
            'base_url': 'https://example.invalid/v1/', 'request_timeout_s': 10, **extra}


def test_make_conversation_builds_the_chat_conversation(tmp_path):
    conversation = teacher.make_conversation(_block(tmp_path), 'ep', 'the prompt', None, 2)
    assert type(conversation) is ChatConversation
    assert conversation.items == [{'role': 'system', 'content': 'the prompt'}]
    assert conversation.tool == chat_tool(tool_spec()) and conversation.cache_key == 'oeh-review-ep'


def test_make_client_builds_the_chat_client_with_the_key_file_and_the_endpoint(tmp_path):
    runtime = make_runtime(tmp_path / 'attempt', api='openai_chat')
    client = teacher.make_client(_block(tmp_path), runtime)
    assert type(client) is ChatClient
    assert client.base == 'https://example.invalid/v1' and client._key == KEY
    assert not (runtime.output / 'teacher').exists()  # unlike claude_code, nothing is written under the episode's output


def test_the_client_does_not_call_the_prompt_or_the_tool(tmp_path):
    def refuse():
        raise AssertionError('the Chat Completions client reads neither: they travel in every request body')
    client = openai_chat.client(_block(tmp_path), make_runtime(tmp_path / 'attempt', api='openai_chat'), refuse, refuse)
    assert type(client) is ChatClient


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_untouched(chat_cfg):
    before = json.dumps(chat_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(chat_cfg))
    assert json.dumps(chat_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert cfg['review']['teacher']['base_url'] == URL  # its own endpoint, no default
    # the flat key makes the transport active, row or not, as it does for the other transport rows
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, 'decision.transport') is openai_chat


def test_validation_refuses_what_it_refused(chat_cfg):
    block = dict(chat_cfg['review']['teacher'], api_key_file='/k')
    with pytest.raises(ValueError, match='base_url required for openai_chat'):
        validate_review({'teacher': {k: v for k, v in block.items() if k != 'base_url'}})
    with pytest.raises(ValueError, match='prices_usd_per_million is required for openai_chat'):
        validate_review({'teacher': {**block, 'prices_usd_per_million': None}})
    with pytest.raises(ValueError, match=r"review.teacher.channel brain runs only the \['codex_app_server'\] teacher so far, "
                                         r"not openai_chat"):
        validate_review({'teacher': {**block, 'channel': 'brain'}})


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(chat_cfg):
    plain = validate_config(copy.deepcopy(chat_cfg))
    rowed = validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, 'decision.transport') is openai_chat


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(chat_cfg):
    frozen = validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.decision.openai_chat'
TRANSPORT_MODULE = 'oeh_policy.chat_teacher'
# (file relative to the package, imported module) -> why the Provider imports outside the definition, and when it stops
PROVIDER_IMPORTS = {
    ('decision/openai_chat.py', TRANSPORT_MODULE):
        'ChatClient and ChatConversation stay in chat_teacher.py, inside source_sha256 and identity_files (R7.6 rule 5); '
        'lazy, inside client/conversation; they move with the recursive identity key (protocol open question 4)',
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
    # teacher.py's two openai_chat branches were its importers; the Consumers now reach it through the registry
    assert _importers(TRANSPORT_MODULE) == {rel for rel, _ in PROVIDER_IMPORTS}
    for consumer in ('teacher.py', 'contracts.py'):
        assert TRANSPORT_MODULE not in _imports(PACKAGE / consumer, 'oeh_policy.' + consumer[:-3])


def test_the_provider_imports_the_definition_at_top_level_and_the_transport_lazily():
    path = PACKAGE / 'decision' / 'openai_chat.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(n.level, n.module) for n in top] == [(1, 'transport_service')]
    lazy = sorted((fn.name, n.level, n.module, tuple(a.name for a in n.names))
                  for fn in tree.body if isinstance(fn, ast.FunctionDef) for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    assert lazy == [('client', 2, 'chat_teacher', ('ChatClient',)),
                    ('conversation', 2, 'chat_teacher', ('ChatConversation',))]
    found = {('decision/openai_chat.py', 'oeh_policy.' + module) for _, _, module, _ in lazy}
    assert found == set(PROVIDER_IMPORTS) and all(PROVIDER_IMPORTS.values())


def test_the_dispatch_has_no_fallback_branch_left():
    """make_client / make_conversation ask the registry for the Provider of dispatched(api) and build nothing themselves:
    no comparison with a transport's name, no transport module imported, one LookupError for a registry without the
    default row."""
    tree = ast.parse((PACKAGE / 'teacher.py').read_text(encoding='utf-8'))
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'make_client', 'make_conversation'}):
        assert not [n for n in ast.walk(fn) if isinstance(n, (ast.Import, ast.ImportFrom))], fn.name
        names = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        assert not names & set(transport.names(plugins.HOST)), fn.name
        raises = [n for n in ast.walk(fn) if isinstance(n, ast.Raise)]
        assert len(raises) == 1 and ast.unparse(raises[0].exc) == 'LookupError(_no_provider(cfg))', fn.name


# --- G5

def test_an_unknown_row_is_refused_before_start(chat_cfg):
    with pytest.raises(ValueError, match='unknown plugin decision.transport.chat'):
        validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [{'id': 'decision.transport.chat'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(chat_cfg):
    with pytest.raises(ValueError, match=r'plugin decision\.transport\.openai_chat: config/model: unknown key'):
        validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [{**ROW, 'config': {'model': 'x'}}]}})
    off = validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == []


def test_a_row_naming_a_transport_the_flat_key_does_not_select_is_refused(chat_cfg):
    responses = copy.deepcopy(chat_cfg)
    responses['review']['teacher']['api'] = 'openai_responses'
    with pytest.raises(ValueError, match=r"plugin decision.transport.openai_chat records .* review.teacher.api is "
                                         r"'openai_responses': set review.teacher.api to 'openai_chat' or drop the row"):
        validate_config({**responses, 'plugins': {'rows': [ROW]}})
    absent = copy.deepcopy(chat_cfg)
    absent['review']['teacher'].pop('api')
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**absent, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(chat_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match='decision.transport.openai_responses records'):
        validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW, {'id': 'decision.transport.openai_responses'}]}})


# --- R3.2 (A3): one active provider at most, with all five rows registered

def test_each_transport_name_has_one_active_row_at_most(chat_cfg):
    host = plugins.HOST
    rows = transport.registered(host)
    assert list(rows) == ['codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code', 'openai_chat', 'dsh']
    for api in (*transport.names(host), None, 'unknown_api'):
        cfg = copy.deepcopy(chat_cfg)
        if api is None:
            cfg['review']['teacher'].pop('api')
        else:
            cfg['review']['teacher']['api'] = api
        active = [row.id for row in host.providers(transport.SERVICE) if host.active(cfg, row.id)]
        assert active == ([transport.ROW_PREFIX + api] if api in rows else []), api
        host.check(cfg)
    composed = validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW]}})
    services = plugins.explain(composed)['services'][transport.SERVICE]
    assert services == {'active': [ROW_ID], 'registered': [transport.ROW_PREFIX + name for name in rows]}


# --- G6: the host loads a frozen configuration; the model-visible bytes are the trunk's

# On the trunk 678ed757f (no row; the openai_chat branches of make_client / make_conversation), with _chat_bytes below run on
# the same inputs (twice): the sha256 of the conversation body after one packet (make_conversation), of the first request body
# TeacherBrain sends (system message, tool and packet, Responses-shaped), and of the wire payload the client POSTs to
# /chat/completions for that body (ChatClient._payload).
TRUNK_CONVERSATION_BODY_SHA256 = "d3d6a5222db7ed4009aedb8babed0cc668c974919d1fe1feeb9fa314f618323f"
TRUNK_FIRST_CALL_BODY_SHA256 = "d697135621966ba6112fae9f78e2204bede2467bd178922adc5a7f9a55d653a4"
TRUNK_FIRST_PAYLOAD_SHA256 = "23fa05b41ead50ea51d97e0b609758a806322f0fca220f72ffee05f2fad2bc28"


def _sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


async def _chat_bytes(teacher_block, tmp_path):
    runtime = make_runtime(tmp_path / 'built', api='openai_chat')
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    built = teacher.TeacherBrain(runtime)  # no client: make_client builds it through the registry
    assert type(built.client) is ChatClient and type(built.conversation) is ChatConversation
    assert built.client.base == URL and built.client._key == KEY
    built.client.closed.set()
    conversation = teacher.make_conversation(runtime.cfg['review']['teacher'], 'ep', 'the prompt', None, 3)
    conversation.add_packet('{"student_proposal": 1}', [IMAGE] * 3, teacher.FIRST_INTRO)
    called = make_runtime(tmp_path / 'called', api='openai_chat')
    called.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(called, client=client)
    await brain._call(packet())
    methods = [payload['method'] for kind, payload in called.events if kind == 'model_call']
    return (_sha(conversation.body()), _sha(client.bodies[0]), _sha(built.client._payload(client.bodies[0])), methods)


@pytest.mark.parametrize('rowed', [True, False])
async def test_model_visible_chat_bytes_through_the_host_are_the_trunks(rowed, chat_cfg, tmp_path):
    given = {**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW]}} if rowed else copy.deepcopy(chat_cfg)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, 'decision.transport') is openai_chat
    conversation, first_call, payload, methods = await _chat_bytes(cfg['review']['teacher'], tmp_path)
    assert (conversation, first_call, payload) == (TRUNK_CONVERSATION_BODY_SHA256, TRUNK_FIRST_CALL_BODY_SHA256,
                                                   TRUNK_FIRST_PAYLOAD_SHA256)
    assert methods == ['teacher_chat']


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(chat_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(chat_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service('decision.transport') is openai_chat
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services']['decision.transport']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service('decision.transport')


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## decision.transport.openai_chat', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
    assert 'LEGACY' not in text.split('## decision.transport.codex_app_server', 1)[0]  # the registry notes: no fallback
