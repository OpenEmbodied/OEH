"""Plugin `decision.transport.claude_code` (L5, E4): the fourth Provider of `decision.transport`, the Claude Code transport
(the user's Claude logins, one `claude -p` process per episode). Gates G1, G2 (local half), G3, G4, G5, G6, G7, G8 of
docs/plugin-gates.md, and R3.2."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy import contracts, plugins, teacher
from oeh_policy.claude_code_teacher import ClaudeCodeClient, ClaudeCodeConversation
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.decision import claude_code, transport_service as transport
from oeh_policy.plugins import registry
from oeh_policy.review import tool_spec
from test_review_mode import review_config
from test_task_tree_runtime import RecordingClient, make_runtime, packet
from test_transport_registry import _imports

ROW_ID = 'decision.transport.claude_code'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent
IMAGE = {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}

# Its entry in the definition's LEGACY table on the trunk 131731be8, before this row replaced it.
TRUNK_LEGACY_CAPABILITIES = {
    'method': 'teacher_claude_code', 'credential': 'claude_accounts_file', 'default_base_url': None,
    'requires_base_url': False, 'effort_scale': 'anthropic', 'billed_per_token': False, 'brain_channel': False,
    'token_budget': False, 'bounded_input': False, 'exact_replay_retry': False, 'pending_image_packets': False,
    'unbounded_timeout': False, 'prestart': False, 'thread_history': False}


def _accounts(tmp_path):
    accounts = tmp_path / 'secrets' / 'claude-accounts.txt'
    accounts.parent.mkdir(exist_ok=True)
    accounts.write_text(str(tmp_path / 'login-a') + '\n')
    return accounts


@pytest.fixture
def claude_cfg(config, tmp_path):
    """A review configuration whose teacher talks over Claude Code: a login list instead of a key file, no prices (not
    billed per token), no base_url of its own."""
    cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
    block = cfg['review']['teacher']
    for key in ('api_key_file', 'base_url', 'prices_usd_per_million'):
        block.pop(key)
    block.update(api='claude_code', claude_accounts_file=str(_accounts(tmp_path)))
    return cfg


# --- the row and the registry

def test_the_row_follows_the_earlier_transport_rows_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == ('decision.transport',) and row.kind == 'method' and row.inject == ()
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.index(ROW_ID) > ids.index('decision.transport.anthropic_messages')  # appended after E3's row (append-only)
    assert transport.check_provider(plugins.HOST.module(row), 'claude_code') is claude_code


def test_its_capabilities_are_its_former_legacy_entry_and_it_left_the_table():
    assert claude_code.CAPABILITIES == TRUNK_LEGACY_CAPABILITIES
    assert list(claude_code.CAPABILITIES) == list(transport.CAPABILITY_KEYS)
    assert not hasattr(transport, 'LEGACY')  # E5 moved the last one, openai_chat; the table is gone
    assert transport.provider(plugins.HOST, 'claude_code') is claude_code
    assert transport.capabilities(plugins.HOST, 'claude_code') == TRUNK_LEGACY_CAPABILITIES
    assert transport.dispatched(plugins.HOST, 'claude_code') == 'claude_code'
    assert transport.method(plugins.HOST, 'claude_code') == 'teacher_claude_code'


def test_the_registry_order_and_so_every_old_table_are_unchanged():
    # the row is appended after the three earlier rows, and claude_code was LEGACY's first entry: names() keeps its order
    assert transport.names(plugins.HOST) == ('codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code',
                                             'openai_chat', 'dsh')
    assert contracts.CLAUDE_APIS == {'anthropic_messages', 'claude_code'}
    assert contracts.TEACHER_CREDENTIALS['claude_code'] == 'claude_accounts_file'
    assert 'claude_code' not in contracts.PAID_TEACHER_APIS and 'claude_code' not in contracts.TEACHER_BASE_URLS
    assert teacher.TEACHER_METHODS['claude_code'] == 'teacher_claude_code'


# --- dispatch: make_client / make_conversation build what the claude_code branches built

def _block(tmp_path, **extra):
    return {'api': 'claude_code', 'model': 'm', 'reasoning_effort': 'high', 'claude_accounts_file': str(_accounts(tmp_path)),
            'request_timeout_s': 10, **extra}


def test_make_conversation_builds_the_claude_code_conversation(tmp_path):
    conversation = teacher.make_conversation(_block(tmp_path), 'ep', 'the prompt', None, 2)
    assert type(conversation) is ClaudeCodeConversation
    assert conversation.schema == tool_spec()['parameters'] and conversation.views == 2
    assert conversation.items == [] and conversation.cache_key == 'oeh-review-ep'


def test_make_client_builds_the_claude_code_client_in_the_attempts_teacher_directory(tmp_path):
    runtime = make_runtime(tmp_path / 'attempt', api='claude_code')
    client = teacher.make_client(_block(tmp_path), runtime)
    try:
        assert type(client) is ClaudeCodeClient
        assert client.workdir == runtime.output / 'teacher' and client.workdir.is_dir()
        assert client.prompt == teacher.runtime_prompt(runtime)
        assert client.schema == teacher.runtime_tool(runtime)['parameters']
        assert client.accounts == [str(tmp_path / 'login-a')]
    finally:
        client.close()


def test_the_client_makes_the_directory_then_reads_the_prompt_then_the_tool(tmp_path):
    runtime = make_runtime(tmp_path / 'attempt', api='claude_code')
    calls = []

    def prompt():
        calls.append(('prompt', (runtime.output / 'teacher').is_dir()))
        return 'the prompt'

    def tool():
        calls.append(('tool', None))
        return {'parameters': {'type': 'object'}}
    client = claude_code.client(_block(tmp_path), runtime, prompt, tool)
    try:
        assert calls == [('prompt', True), ('tool', None)]  # the order of the legacy branch's arguments
        assert client.prompt == 'the prompt' and client.schema == {'type': 'object'}
    finally:
        client.close()


# --- G1: no row, no change

def test_without_the_row_the_configuration_is_untouched(claude_cfg):
    before = json.dumps(claude_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(claude_cfg))
    assert json.dumps(claude_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert cfg['review']['teacher']['base_url'] == contracts.TEACHER_DEFAULTS['base_url']  # no default_base_url, as before
    # the flat key makes the transport active, row or not, as it does for the other transport rows
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, 'decision.transport') is claude_code


# --- G2 (local half): the row lowers to no flat key

def test_the_row_adds_only_its_record_to_the_configuration(claude_cfg):
    plain = validate_config(copy.deepcopy(claude_cfg))
    rowed = validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    assert plugins.service(rowed, 'decision.transport') is claude_code


# --- G3

def test_a_frozen_composition_with_the_row_validates_again_unchanged(claude_cfg):
    frozen = validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW]}})
    again = validate_config(json.loads(json.dumps(frozen)))
    assert encoded(again) == encoded(frozen)
    with pytest.raises(ValueError, match='is not what the rows compose'):
        validate_config({**copy.deepcopy(frozen), 'plugins': {**frozen['plugins'], 'composed': []}})


# --- G4

PROVIDER = 'oeh_policy.decision.claude_code'
TRANSPORT_MODULE = 'oeh_policy.claude_code_teacher'
# (file relative to the package, imported module) -> why the Provider imports outside the definition, and when it stops
PROVIDER_IMPORTS = {
    ('decision/claude_code.py', TRANSPORT_MODULE):
        'ClaudeCodeClient and ClaudeCodeConversation stay in claude_code_teacher.py, inside source_sha256 and '
        'identity_files (R7.6 rule 5); lazy, inside client/conversation; they move with the recursive identity key '
        '(protocol open question 4)',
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
    # teacher.py's two claude_code branches were its importers; the Consumers now reach it through the registry
    assert _importers(TRANSPORT_MODULE) == {rel for rel, _ in PROVIDER_IMPORTS}
    for consumer in ('teacher.py', 'contracts.py'):
        assert TRANSPORT_MODULE not in _imports(PACKAGE / consumer, 'oeh_policy.' + consumer[:-3])


def test_the_provider_imports_the_definition_at_top_level_and_the_transport_lazily():
    path = PACKAGE / 'decision' / 'claude_code.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert [(n.level, n.module) for n in top] == [(1, 'transport_service')]
    lazy = sorted((fn.name, n.level, n.module, tuple(a.name for a in n.names))
                  for fn in tree.body if isinstance(fn, ast.FunctionDef) for n in ast.walk(fn) if isinstance(n, ast.ImportFrom))
    assert lazy == [('client', 2, 'claude_code_teacher', ('ClaudeCodeClient',)),
                    ('conversation', 2, 'claude_code_teacher', ('ClaudeCodeConversation',))]
    found = {('decision/claude_code.py', 'oeh_policy.' + module) for _, _, module, _ in lazy}
    assert found == set(PROVIDER_IMPORTS) and all(PROVIDER_IMPORTS.values())


# --- G5

def test_an_unknown_row_is_refused_before_start(claude_cfg):
    with pytest.raises(ValueError, match='unknown plugin decision.transport.claude'):
        validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [{'id': 'decision.transport.claude'}]}})


def test_a_row_with_a_config_is_refused_not_ignored(claude_cfg):
    with pytest.raises(ValueError, match=r'plugin decision\.transport\.claude_code: config/model: unknown key'):
        validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [{**ROW, 'config': {'model': 'x'}}]}})
    off = validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert off['plugins']['composed'] == []


def test_a_row_naming_a_transport_the_flat_key_does_not_select_is_refused(claude_cfg):
    anthropic = copy.deepcopy(claude_cfg)
    anthropic['review']['teacher'].update(api='anthropic_messages', api_key_file='/k',
                                          prices_usd_per_million={'input': 1, 'cached_input': 0.1, 'output': 2})
    with pytest.raises(ValueError, match=r"plugin decision.transport.claude_code records .* review.teacher.api is "
                                         r"'anthropic_messages': set review.teacher.api to 'claude_code' or drop the row"):
        validate_config({**anthropic, 'plugins': {'rows': [ROW]}})
    absent = copy.deepcopy(claude_cfg)
    absent['review']['teacher'].pop('api')
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**absent, 'plugins': {'rows': [ROW]}})
    fast = {k: v for k, v in copy.deepcopy(claude_cfg).items() if k != 'review'}
    with pytest.raises(ValueError, match='review.teacher.api is None'):
        validate_config({**fast, 'mode': 'fast', 'plugins': {'rows': [ROW]}})
    with pytest.raises(ValueError, match='decision.transport.anthropic_messages records'):
        validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW, {'id': 'decision.transport.anthropic_messages'}]}})


# --- R3.2 (A3): one active provider at most, with four rows registered

def test_each_transport_name_has_one_active_row_at_most(claude_cfg):
    host = plugins.HOST
    rows = transport.registered(host)
    assert list(rows)[:4] == ['codex_app_server', 'openai_responses', 'anthropic_messages', 'claude_code']
    for api in (*transport.names(host), None, 'unknown_api'):
        cfg = copy.deepcopy(claude_cfg)
        if api is None:
            cfg['review']['teacher'].pop('api')
        else:
            cfg['review']['teacher']['api'] = api
        active = [row.id for row in host.providers(transport.SERVICE) if host.active(cfg, row.id)]
        assert active == ([transport.ROW_PREFIX + api] if api in rows else []), api
        host.check(cfg)
    composed = validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW]}})
    services = plugins.explain(composed)['services'][transport.SERVICE]
    assert services == {'active': [ROW_ID], 'registered': [transport.ROW_PREFIX + name for name in rows]}


# --- G6: the host loads a frozen configuration; the model-visible bytes are the trunk's

# On the trunk 131731be8 (no row; the claude_code branches of make_client / make_conversation), with _claude_code_bytes
# below run on the same inputs (twice, in different temporary directories): the sha256 of the conversation body after one
# packet (make_conversation), of the first request body TeacherBrain sends (the packet: Claude Code holds the history), and
# of the command line the client launches `claude -p` with (the system prompt, the --json-schema, model and effort; the
# random session id replaced by `<session>`).
TRUNK_CONVERSATION_BODY_SHA256 = "81f1d6c331cf27ce7bd9bb673cb7de171613b472a2cca88f0bbdf89cf75cf672"
TRUNK_FIRST_CALL_BODY_SHA256 = "720cc76c87d1a604a53b1d6eeba7954cda9ca926ff29b0ab5d32f2540b59d46b"
TRUNK_ARGV_SHA256 = "853950e5ccbeaa4c7377ff28d7fa12b108ad3e9cfa98bfc22b800c7c9f0cb13a"


def _sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else encoded(value)).hexdigest()


async def _claude_code_bytes(teacher_block, tmp_path):
    runtime = make_runtime(tmp_path / 'built', api='claude_code')
    runtime.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    built = teacher.TeacherBrain(runtime)  # no client: make_client builds it through the registry
    try:
        assert type(built.client) is ClaudeCodeClient and type(built.conversation) is ClaudeCodeConversation
        assert built.client.prompt == built.prompt and built.client.workdir == runtime.output / 'teacher'
        assert built.client.schema == teacher.runtime_tool(runtime)['parameters']
        argv = [('<session>' if arg == built.client.session_id else arg) for arg in built.client._argv()]
    finally:
        built.client.close()
    conversation = teacher.make_conversation(runtime.cfg['review']['teacher'], 'ep', 'the prompt', None, 3)
    conversation.add_packet('{"student_proposal": 1}', [IMAGE] * 3, teacher.FIRST_INTRO)
    called = make_runtime(tmp_path / 'called', api='claude_code')
    called.cfg['review']['teacher'] = copy.deepcopy(teacher_block)
    client = RecordingClient()
    brain = teacher.TeacherBrain(called, client=client)
    await brain._call(packet())
    methods = [payload['method'] for kind, payload in called.events if kind == 'model_call']
    return _sha(conversation.body()), _sha(client.bodies[0]), _sha(json.dumps(argv).encode()), methods


@pytest.mark.parametrize('rowed', [True, False])
async def test_model_visible_claude_code_bytes_through_the_host_are_the_trunks(rowed, claude_cfg, tmp_path):
    given = {**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW]}} if rowed else copy.deepcopy(claude_cfg)
    frozen = tmp_path / 'frozen.json'
    frozen.write_text(json.dumps(validate_config(given)))
    cfg = validate_config(json.loads(frozen.read_text()))
    assert plugins.service(cfg, 'decision.transport') is claude_code
    conversation, first_call, argv, methods = await _claude_code_bytes(cfg['review']['teacher'], tmp_path)
    assert (conversation, first_call, argv) == (TRUNK_CONVERSATION_BODY_SHA256, TRUNK_FIRST_CALL_BODY_SHA256,
                                                TRUNK_ARGV_SHA256)
    assert methods == ['teacher_claude_code']


# --- G7

def test_disposing_an_activation_of_the_row_leaves_no_registration(claude_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(claude_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service('decision.transport') is claude_code
    assert ROW_ID in activation.registrations()['plugins'] and activation.registrations()['services']['decision.transport']
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service('decision.transport')


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'decision' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## decision.transport.claude_code', 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
