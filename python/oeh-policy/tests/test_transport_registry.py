"""Plugin `decision.transport.codex_app_server` (L5, E1): Service Definition `decision.transport_service`, Provider
`decision.codex_app_server`, the registry of review-teacher transports (every transport a row since E5, no fallback).
Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md, and R3.2 (one active provider)."""
import ast
import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import contracts, plugins, teacher
from oeh_policy.codex_teacher import CodexClient, CodexConversation
from oeh_policy.contracts import digest, encoded, validate_config, validate_review
from oeh_policy.decision import codex_app_server, openai_responses, transport_service as transport
from oeh_policy.plugins import registry
from oeh_plugins import Host, Manifest
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet

ROW_ID = 'decision.transport.codex_app_server'
ROW = {'id': ROW_ID}
# Every transport row, in registry order (E2 appended openai_responses after codex_app_server, E3 anthropic_messages, E4
# claude_code, E5 openai_chat; the DSH migration line appended dsh).
TRANSPORT_ROWS = [ROW_ID, 'decision.transport.openai_responses', 'decision.transport.anthropic_messages',
                  'decision.transport.claude_code', 'decision.transport.openai_chat', 'decision.transport.dsh']
PACKAGE = Path(oeh_policy.__file__).parent
IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}

# The tables as oeh_policy.contracts and oeh_policy.teacher spelled them out on the trunk (f79faf03d), plus the dsh row
# (DSH migration line, 2026-11-18: a subscription transport on the Codex logins, OpenAI effort scale).
OLD_TABLES = {
    'TEACHER_APIS': {'openai_responses', 'codex_app_server', 'anthropic_messages', 'claude_code', 'openai_chat', 'dsh'},
    'PAID_TEACHER_APIS': {'openai_responses', 'anthropic_messages', 'openai_chat'},
    'TEACHER_CREDENTIALS': {'openai_responses': 'api_key_file', 'codex_app_server': 'codex_accounts_file',
                            'anthropic_messages': 'api_key_file', 'claude_code': 'claude_accounts_file',
                            'openai_chat': 'api_key_file', 'dsh': 'codex_accounts_file'},
    'CLAUDE_APIS': {'anthropic_messages', 'claude_code'},
    'BRAIN_CHANNEL_APIS': {'codex_app_server'},
    'TEACHER_BASE_URLS': {'anthropic_messages': 'https://api.anthropic.com'},
}
OLD_METHODS = {'codex_app_server': 'teacher_codex', 'anthropic_messages': 'teacher_anthropic',
               'claude_code': 'teacher_claude_code', 'openai_chat': 'teacher_chat', 'dsh': 'teacher_dsh'}


def codex_teacher_block(tmp_path):
    accounts = tmp_path / 'codex-homes.txt'
    accounts.write_text(str(tmp_path / 'login-a') + '\n')
    return {'api': 'codex_app_server', 'model': 'synthetic-teacher', 'reasoning_effort': 'high',
            'codex_accounts_file': str(accounts), 'request_timeout_s': 10, 'max_attempts': 1, 'retry_delays_s': [0]}


@pytest.fixture
def codex_cfg(config, tmp_path):
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    cfg['review']['teacher'] = codex_teacher_block(tmp_path)
    return cfg


# --- the registry

def test_the_row_is_registered_after_the_earlier_rows_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == ('decision.transport',) and row.kind == 'method' and row.inject == () and row.config_schema == registry.NO_CONFIG
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('memory.store')  # appended: earlier rows keep their order
    assert [p.id for p in plugins.providers('decision.transport')] == TRANSPORT_ROWS
    assert transport.check_provider(plugins.HOST.module(row), 'codex_app_server') is codex_app_server


def test_the_registry_lists_the_rows_and_nothing_else():
    # the rows in registry order (E5 moved the last LEGACY transport into a row; the table and the fallback are gone): the
    # order TEACHER_APIS and the other tables had since E1
    assert transport.names(plugins.HOST) == ('codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code',
                                             'openai_chat', 'dsh')
    assert transport.names(plugins.HOST) == tuple(transport.registered(plugins.HOST))
    assert not hasattr(transport, 'LEGACY')
    assert transport.provider(plugins.HOST, 'codex_app_server') is codex_app_server
    for name in ('nope', None, ['codex_app_server']):
        assert transport.provider(plugins.HOST, name) is None
    assert transport.dispatched(plugins.HOST, 'nope') == transport.dispatched(plugins.HOST, None) == transport.DEFAULT
    assert contracts.TEACHER_DEFAULTS['api'] == transport.DEFAULT


def test_the_old_tables_keep_their_names_and_values():
    for name, value in OLD_TABLES.items():
        got = getattr(contracts, name)
        assert got == value and type(got) is type(value), name
    from oeh_policy.contracts import BRAIN_CHANNEL_APIS, TEACHER_APIS  # from-imports reach them too
    assert TEACHER_APIS == OLD_TABLES['TEACHER_APIS'] and BRAIN_CHANNEL_APIS == {'codex_app_server'}
    assert teacher.TEACHER_METHODS == OLD_METHODS
    from oeh_policy.teacher_bridge import TEACHER_METHODS
    assert TEACHER_METHODS == OLD_METHODS
    assert contracts.EFFORTS == {'none', 'minimal', 'low', 'medium', 'high', 'xhigh'}
    assert contracts.ANTHROPIC_EFFORTS == {'low', 'medium', 'high', 'xhigh', 'max'}
    with pytest.raises(AttributeError):
        contracts.NOT_A_TABLE  # noqa: B018
    with pytest.raises(AttributeError):
        teacher.NOT_A_TABLE  # noqa: B018


def test_each_inline_name_test_is_now_a_capability_with_the_same_members():
    having = {key: set(transport.having(plugins.HOST, key)) for key in transport.BOOLEAN_CAPABILITIES}
    codex = {'codex_app_server'}
    assert having == {'requires_base_url': {'openai_chat'}, 'billed_per_token': OLD_TABLES['PAID_TEACHER_APIS'],
                      'brain_channel': codex, 'token_budget': {'codex_app_server', 'openai_responses'},
                      'bounded_input': {'codex_app_server', 'openai_responses'}, 'exact_replay_retry': codex,
                      'pending_image_packets': codex, 'unbounded_timeout': codex, 'prestart': codex, 'thread_history': codex}
    assert {name: transport.method(plugins.HOST, name) for name in transport.names(plugins.HOST)} == {
        **OLD_METHODS, 'openai_responses': 'teacher_responses'}
    assert transport.method(plugins.HOST, 'nope') == transport.method(plugins.HOST, None) == 'teacher_responses'


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_untouched(codex_cfg):
    before = json.dumps(codex_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(codex_cfg))
    assert json.dumps(codex_cfg, sort_keys=True) == before and 'plugins' not in cfg
    # the flat key makes the transport active, row or not, as backend.openwam is without a backend block
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, 'decision.transport') is codex_app_server
    other = validate_config({**copy.deepcopy(codex_cfg), 'review': {**codex_cfg['review'], 'teacher': {
        **codex_cfg['review']['teacher'], 'api': 'openai_responses', 'api_key_file': '/k',
        'prices_usd_per_million': {'input': 1, 'cached_input': 0.1, 'output': 2}}}})
    assert not plugins.active(other, ROW_ID) and plugins.service(other, 'decision.transport') is openai_responses  # E2's row


def test_the_frozen_review_block_is_unchanged():
    template = json.loads((PACKAGE.parent / 'examples' / 'openwam-review.template.json').read_text())
    from test_frozen_review_parity import FROZEN_REVIEW_SHA256
    assert digest(validate_review(template['review'])) == FROZEN_REVIEW_SHA256


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(codex_cfg):
    plain = validate_config(copy.deepcopy(codex_cfg))
    rowed = validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, 'decision.transport') is codex_app_server


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(codex_cfg):
    frozen = validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

CODEX_MODULES = {'oeh_policy.codex_teacher', 'oeh_policy.decision.codex_app_server'}
CONSUMERS = ('teacher.py', 'contracts.py')
# (file relative to the package, imported module) -> why it still imports the transport directly, and the lane that removes it
ALLOWED = {
    ('runtime.py', 'oeh_policy.codex_teacher'): 'prestart, the hand-over relay and the account list; runtime.py frozen until lane G',
    ('model.py', 'oeh_policy.codex_teacher'): 'prestarts the app-server with the policy server; a prestart capability after E5',
    ('ebench_entry.py', 'oeh_policy.codex_teacher'): 'prestart in the entry point; bench lane (B7) with a prestart capability',
    ('robocasa365_entry.py', 'oeh_policy.codex_teacher'): 'same (B4)',
    ('robocasa_gr1_entry.py', 'oeh_policy.codex_teacher'): 'same (B5)',
    ('robotwin_entry.py', 'oeh_policy.codex_teacher'): 'same (B2 follow-up)',
    ('vlabench_entry.py', 'oeh_policy.codex_teacher'): 'same (B6)',
    ('libero_server.py', 'oeh_policy.codex_teacher'): 'same (B3)',
    ('teacher_bridge.py', 'oeh_policy.codex_teacher'): 'the brain channel lane drives Codex only (Rust twin, R13.4)',
    ('context/stage_reset.py', 'oeh_policy.codex_teacher'): 'context lane (F13, context.compaction)',
    ('context/provider_reconstruction.py', 'oeh_policy.codex_teacher'): 'context lane (F8+)',
    ('memory/stmem_semantic_client.py', 'oeh_policy.codex_teacher'): 'stmem semantic transport (SemanticClient\'s cfg["api"] dispatch; F7b moved it out of perception/stmem_perception.py), the transport is lane E\'s',
    ('decision/codex_app_server.py', 'oeh_policy.codex_teacher'): 'the Provider of the transport (lazy, inside client/conversation)',
}


def _imports(path, module_name):
    found = set()
    parts = module_name.split('.')
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            found |= {module} | {f'{module}.{alias.name}' for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def test_the_consumers_reach_the_transport_through_the_definition_only():
    for name in CONSUMERS:
        found = _imports(PACKAGE / name, 'oeh_policy.' + name[:-3])
        assert not found & CODEX_MODULES, (name, found & CODEX_MODULES)
        assert 'oeh_policy.decision.transport_service' in found


def test_importers_of_the_codex_transport_are_the_listed_ones():
    found = set()
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel == 'codex_teacher.py':
            continue
        found |= {(rel, module) for module in _imports(path, 'oeh_policy.' + rel[:-3].replace('/', '.')) & CODEX_MODULES}
    assert found == set(ALLOWED), sorted(found ^ set(ALLOWED))
    assert all(ALLOWED.values())


def test_the_definition_imports_nothing_of_the_package_and_the_provider_only_the_definition():
    definition = [n for n in ast.walk(ast.parse((PACKAGE / 'decision' / 'transport_service.py').read_text()))
                  if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert all(isinstance(n, ast.ImportFrom) and n.level == 0 and n.module in {'__future__', 'collections.abc'} for n in definition)
    top = [n for n in ast.parse((PACKAGE / 'decision' / 'codex_app_server.py').read_text()).body
           if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(n.level, n.module) for n in top] == [(1, 'transport_service')]  # codex_teacher only inside client/conversation


# --- G5

def test_an_unknown_row_is_refused_before_start(codex_cfg):
    with pytest.raises(ValueError, match='unknown plugin decision.transport.codex'):
        validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [{'id': 'decision.transport.codex'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(codex_cfg):
    with pytest.raises(ValueError, match=r'plugin decision\.transport\.codex_app_server: config/model: unknown key'):
        validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [{**ROW, 'config': {'model': 'x'}}]}})
    off = validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == []


def test_a_row_naming_a_transport_the_flat_key_does_not_select_is_refused(codex_cfg):
    responses = copy.deepcopy(codex_cfg)
    responses['review']['teacher'] = {**responses['review']['teacher'], 'api': 'openai_responses'}
    with pytest.raises(ValueError, match=r"plugin decision.transport.codex_app_server records .* review.teacher.api is 'openai_responses'"):
        validate_config({**responses, 'plugins': {'rows': [ROW]}})
    absent = copy.deepcopy(codex_cfg)
    absent['review']['teacher'].pop('api')
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**absent, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(codex_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})


def test_a_consumer_of_the_service_without_an_active_provider_is_refused_before_start(codex_cfg):
    consumer = Manifest('decision.consumer', 'builtins', package='', inject=('decision.transport',), enabled='bool', validate=None)
    host = Host('oeh_policy', plugins.EVENTS, lambda: (consumer, plugins.HOST.manifest(ROW_ID)))
    with pytest.raises(ValueError, match=r"plugin decision.consumer needs \['decision.transport'\]"):
        host.check({'review': {'teacher': {'api': 'openai_responses'}}})
    host.check(codex_cfg)


def _module(**overrides):
    attrs = {k: getattr(codex_app_server, k) for k in transport.LIFECYCLE + transport.PROVIDER_API}
    attrs.update(overrides)
    module = types.ModuleType('stub_transport')
    for key, value in attrs.items():
        if value is not None:
            setattr(module, key, value)
    return module


def test_a_provider_outside_the_contract_is_refused():
    with pytest.raises(ValueError, match=r"missing \['conversation'\]"):
        transport.check_provider(_module(conversation=None))
    with pytest.raises(ValueError, match='exports both a transport class'):
        transport.check_provider(_module(TRANSPORT=type('Transport', (), {})))
    with pytest.raises(ValueError, match="is the transport 'codex_app_server', but its row is decision.transport.other"):
        transport.check_provider(_module(), 'other')
    with pytest.raises(ValueError, match=r"missing \['thread_history'\]"):
        transport.check_provider(_module(CAPABILITIES={k: v for k, v in codex_app_server.CAPABILITIES.items() if k != 'thread_history'}))
    with pytest.raises(ValueError, match='must be booleans'):
        transport.check_provider(_module(CAPABILITIES={**codex_app_server.CAPABILITIES, 'brain_channel': 1}))
    with pytest.raises(ValueError, match='effort_scale must be one of'):
        transport.check_provider(_module(CAPABILITIES={**codex_app_server.CAPABILITIES, 'effort_scale': 'deepseek'}))


def test_a_malformed_transport_row_is_refused():
    # (E5 removed the other half, a row that was also a LEGACY entry: with no LEGACY table that refusal has no trigger)
    def host(*rows):
        return Host('oeh_policy', plugins.EVENTS, lambda: rows)
    bad = Manifest('decision.codex', 'decision.codex_app_server', provide=('decision.transport',), validate=None)
    with pytest.raises(ValueError, match='its row id must be decision.transport.<transport>'):
        transport.registered(host(bad))


# --- R3.2 (A3): decision.transport has one active provider at most; every transport is a row, there is no fallback

def _with_api(cfg, api):
    cfg = copy.deepcopy(cfg)
    if api is None:
        cfg['review']['teacher'].pop('api')
    else:
        cfg['review']['teacher']['api'] = api
    return cfg


def _stub_row(monkeypatch, name, enabled):
    module = types.ModuleType(f'e1_stub_transport_{name}')
    module.enabled = enabled
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return Manifest(transport.ROW_PREFIX + name, module.__name__, package='', provide=(transport.SERVICE,), validate=None)


def test_one_transport_row_is_active_at_most_and_every_transport_has_its_provider(codex_cfg):
    """Host.check refuses a service with two active providers (R3.2). A transport row is active exactly when
    review.teacher.api names it, so no two rows are active together; and every transport name gets one implementation, its
    row's Provider (since E5 there is no fallback branch)."""
    host = plugins.HOST
    rows = transport.registered(host)
    for api in (*transport.names(host), None, 'unknown_api'):
        cfg = _with_api(codex_cfg, api)
        active = [row.id for row in host.providers(transport.SERVICE) if host.active(cfg, row.id)]
        assert active == ([transport.ROW_PREFIX + api] if api in rows else []), api
        assert host.snapshot(cfg)['services'][transport.SERVICE] == {'active': active, 'registered': TRANSPORT_ROWS}
        host.check(cfg)
        if api in transport.names(host):
            assert transport.provider(host, api) is not None, api
    composed = validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [ROW]}})
    assert plugins.explain(composed)['services'][transport.SERVICE]['active'] == [ROW_ID]


def test_transport_rows_exclude_each_other_and_a_row_active_beside_another_is_refused(codex_cfg, monkeypatch):
    """What E2-E5 add: a second row of the same shape (active when review.teacher.api names it) never makes two active
    providers; a row whose enabled() ignores the transport's name is refused by Host.check before start."""
    def names(name):
        return lambda cfg: ((cfg.get('review') or {}).get('teacher') or {}).get('api') == name
    codex = plugins.HOST.manifest(ROW_ID)
    pair = Host('oeh_policy', plugins.EVENTS, lambda: (codex, _stub_row(monkeypatch, 'stub_chat', names('stub_chat'))))
    for api, expected in (('codex_app_server', [ROW_ID]), ('stub_chat', ['decision.transport.stub_chat']), ('openai_responses', [])):
        cfg = _with_api(codex_cfg, api)
        pair.check(cfg)
        assert pair.snapshot(cfg)['services'][transport.SERVICE]['active'] == expected
    loose = Host('oeh_policy', plugins.EVENTS, lambda: (codex, _stub_row(monkeypatch, 'stub_always', bool)))
    with pytest.raises(ValueError, match=r"service decision.transport has 2 active providers "
                                         r"\['decision.transport.codex_app_server', 'decision.transport.stub_always'\]"):
        loose.check(codex_cfg)


# --- G6: the host loads a frozen configuration; the model-visible bytes are the trunk's

# On the trunk f79faf03d, with _codex_bytes below run on the same inputs: the sha256 of the conversation body after one
# packet (make_conversation), and of the first request body TeacherBrain sends (prompt, tool and packet).
TRUNK_CONVERSATION_BODY_SHA256 = "15c37122d9597de41aa2f9aae4986e6a0eedde08e3f0f575e9aa4170a3d34204"
TRUNK_FIRST_CALL_BODY_SHA256 = "e00e2796745898ee60596e1c93baecd4b5f2333bfb6952f53a8c4382ddab74c9"


async def _codex_bytes(teacher_block, tmp_path):
    runtime = make_runtime(tmp_path / 'built', api='codex_app_server')
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    built = teacher.TeacherBrain(runtime)  # no client: make_client builds it through the registry
    assert type(built.client) is CodexClient and type(built.conversation) is CodexConversation
    assert built.client.prompt == built.prompt and built.client.workdir == runtime.output / 'teacher'
    built.client.close()
    conversation = teacher.make_conversation(runtime.cfg['review']['teacher'], 'ep', 'the prompt', None, 3)
    conversation.add_packet('{"student_proposal": 1}', [IMAGE] * 3, teacher.FIRST_INTRO)
    called = make_runtime(tmp_path / 'called', api='codex_app_server')
    called.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(called, client=client)
    assert client.prompt == brain.prompt  # prestart: the brain hands its prompt to a client it was given
    await brain._call(packet())
    methods = [payload['method'] for kind, payload in called.events if kind == 'model_call']
    return (hashlib.sha256(encoded(conversation.body())).hexdigest(), hashlib.sha256(encoded(client.bodies[0])).hexdigest(),
            methods)


async def test_model_visible_codex_bytes_through_the_host_are_the_trunks(codex_cfg, tmp_path):
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [ROW]}})))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, 'decision.transport') is codex_app_server
    conversation, first_call, methods = await _codex_bytes(cfg['review']['teacher'], tmp_path)
    assert (conversation, first_call) == (TRUNK_CONVERSATION_BODY_SHA256, TRUNK_FIRST_CALL_BODY_SHA256)
    assert methods == ['teacher_codex']


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(codex_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(codex_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service('decision.transport') is codex_app_server
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services']['decision.transport']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service('decision.transport')


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    assert '## decision.transport.codex_app_server' in text
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in text, heading
