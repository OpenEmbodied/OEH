"""The manifests. Row order is what validators run in; dependencies are in `inject`.

Backends: `backend.openwam` is in this package; every other backend is a distribution that registers an entry point in the
group `oeh_policy.backends`, and becomes the row `backend.<name>`. An entry point naming a module (`name = "pkg"`) is a module
row honouring oeh_policy.backends' contract; one naming a class (`name = "pkg:Class"`, oeh_policy.model.load_backend's
contract, as oeh-backend-wallx registers) is a class row, whose code is oeh_policy.backends.classes and which resolves to
load_backend(name). A class row's capabilities are its manifest's (class_row(name, capabilities)); the rows built from an
entry point or a discovered package declare none.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from importlib.metadata import entry_points

from oeh_plugins import Manifest

BACKEND_GROUP = 'oeh_policy.backends'


def backend_row(name, module, package=None):
    return Manifest(f'backend.{name}', module, package=package, kind='backend', provide=('policy.backend',),
                    enabled='enabled', validate='validate_config', phase='backend')


def class_row(name, capabilities=None):
    """A backend class (load_backend's contract: an entry point `pkg:Class`, `module:attr`, or oeh_backend_<name>.BACKEND).

    Its switch is backends.classes.switch(row id), an identifier of its own (`enabled_<name>`), and its validator is
    backends.classes.validate_config, which checks nothing, so the row's document passes the shared schema
    oeh.plugin_manifest.v1. `capabilities` are the class's fixed capabilities (docs/plugin-protocol.md R1.8): exactly
    oeh_policy.backends.CAPABILITY_KEYS, refused here otherwise; backends.capabilities(cfg) reads them from this manifest.
    The rows built from an entry point or a discovered package (external_backends, discover) declare none."""
    from ..backends import check_capabilities
    from ..backends.classes import switch
    row_id = f'backend.{name}'
    if capabilities is not None:
        check_capabilities(row_id, capabilities)
    return Manifest(row_id, 'backends.classes', kind='backend', provide=('policy.backend',), enabled=switch(row_id),
                    validate='validate_config', phase='backend', capabilities=capabilities)


@lru_cache(maxsize=None)
def external_backends():
    rows = []
    for point in sorted(entry_points(group=BACKEND_GROUP), key=lambda point: point.name):
        if point.name == 'openwam':
            raise ValueError('backend.openwam is oeh_policy\'s own; an entry point may not replace it')
        if ':' in point.value:
            rows.append(class_row(point.name))
        else:
            rows.append(backend_row(point.name, point.value.strip(), package=''))
    return tuple(rows)


# A row that takes no config: absent, null or {} -- exactly what memory.clock's and memory.store's validators accept.
NO_CONFIG = {'type': ['object', 'null'], 'additionalProperties': False}

SCENE = 'scene.poses'  # object poses and the task's judgements, as a skill or a trigger reads them: the truth and the
# perception provide it under one name, told apart by kind only (an evaluation profile admits no truth row)

BUILTIN = (
    backend_row('openwam', 'backends.openwam'),
    Manifest('truth.sim_probe', 'sim_truth', kind='truth', provide=(SCENE,), enabled='enabled', validate=None),
    Manifest('perception.pose_provider', 'perception.providers', kind='perception', provide=(SCENE,), enabled='pose_enabled',
             validate=None),
    # L3 scene.locate (D1): module perception.locate exports the definition's names and `make`; same switch as before
    Manifest('perception.locate', 'perception.locate', kind='perception', provide=('scene.locate',), enabled='enabled', validate=None),
    # L6 memory.clock (F1): module memory.clock re-exports memory_time and event_tree_time; its validator runs in the pass the
    # backend validators run in, the one pass the host runs in oeh_policy.contracts.validate_config
    Manifest('memory.clock', 'memory.clock', provide=('memory.clock',), enabled='enabled', validate='validate_config', phase='backend',
             config_schema=NO_CONFIG),
    # L6 memory.store (F2): module memory.store re-exports RecordStore, ActionHistory, StateRegistry and EpisodeMemory; same pass as clock
    Manifest('memory.store', 'memory.store', provide=('memory.store',), enabled='enabled', validate='validate_config', phase='backend',
             config_schema=NO_CONFIG),
    # L5 decision.transport (E1): the Codex app-server transport (module decision.codex_app_server, function form). Active when
    # review.teacher.api names it; the row lowers to no key and is refused when that flat key names another transport. Every
    # transport is such a row (E1-E5); the definition (oeh_policy.decision.transport_service) has no fallback.
    Manifest('decision.transport.codex_app_server', 'decision.codex_app_server', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.transport (E2): the OpenAI Responses transport, the definition's DEFAULT (module decision.openai_responses,
    # function form). Same switch and shape as the codex row: active when review.teacher.api names it, lowers to no key.
    Manifest('decision.transport.openai_responses', 'decision.openai_responses', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, play_tic_tac_toe (D2): per-task Provider, selectable by a row, never on by default; takes no config
    Manifest('perception.locate.ttt', 'perception.locate_ttt', kind='perception', provide=('scene.locate',), enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, pour_liquid_into_cup (D3): per-task Provider like the ttt row; its locator is the default Locator with the
    # bottle and the cup read standing, handed in by the Provider; takes no config
    Manifest('perception.locate.pour', 'perception.locate_pour', kind='perception', provide=('scene.locate',), enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.transport (E3): the Anthropic Messages transport (module decision.anthropic_messages, function form). Same
    # switch and shape as the codex row: active when review.teacher.api names it, lowers to no key.
    Manifest('decision.transport.anthropic_messages', 'decision.anthropic_messages', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, fold_clothes (D4): per-task Provider like the ttt row; the garment service asks a SAM3 served elsewhere
    # through the definition's SharedSam3; takes no config
    Manifest('perception.locate.garment', 'perception.locate_garment', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.transport (E4): the Claude Code transport (module decision.claude_code, function form). Same switch and
    # shape as the codex row: active when review.teacher.api names it, lowers to no key.
    Manifest('decision.transport.claude_code', 'decision.claude_code', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, stack_blocks (D5): per-task Provider like the garment row; the block service asks a SAM3 served elsewhere
    # through the definition's SharedSam3; takes no config
    Manifest('perception.locate.block', 'perception.locate_block', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.transport (E5): any OpenAI-compatible Chat Completions endpoint (module decision.openai_chat, function form),
    # the last transport to become a row. Same switch and shape as the codex row: active when review.teacher.api names it,
    # lowers to no key.
    Manifest('decision.transport.openai_chat', 'decision.openai_chat', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.transport: DeepSeek Harness drives the review conversation (module decision.dsh, function form). Same switch
    # and shape as the claude_code row: active when review.teacher.api names it, lowers to no key.
    Manifest('decision.transport.dsh', 'decision.dsh', provide=('decision.transport',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, store_laptop_and_headphones (D6): per-task Provider like the block row; the store service keeps its own
    # SharedSam3 (masks picked by label) and takes the rest from the definition; takes no config
    Manifest('perception.locate.store', 'perception.locate_store', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L6 context.budget (F3): the episode's input reservation ledger (module input_budget, function form; it stays at the
    # package's top level, inside the identity). Active when review.teacher.input_context runs the ledger (enforce_budget not
    # false, no review.llm_token_budget); the row lowers to no key and is refused when the flat keys do not turn it on.
    Manifest('context.budget.input', 'input_budget', provide=('context.budget',), enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, fasten_screws (D7): per-task Provider like the store row; the fasten service reads colour and one table
    # homography (no SAM3) and still reaches the definition's objects through locate_service and review_locate; takes no config
    Manifest('perception.locate.fasten', 'perception.locate_fasten', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L6 context.budget (F4): the episode's LLM input+output cutoff (module llm_budget, function form; it stays at the package's
    # top level, inside the identity). Active when review.llm_token_budget is set; it wraps the teacher's transport client. The
    # row lowers to no key and is refused when the flat key does not turn it on.
    Manifest('context.budget.llm', 'llm_budget', provide=('context.budget',), enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, arrange_largest_number's digit readout (D8): per-task Provider like the fasten row; the readout
    # (digit_locate, digit_read: a model call inside the service) is served by the arrange service, which the row names and
    # the arrange row owns; takes no config
    Manifest('perception.locate.digit', 'perception.locate_digit', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L6 context.estimate (F5): the estimate of a review-teacher call's input before it is sent (module context.input_context,
    # function form; oeh_policy.input_context is the same module). Active when review.teacher.input_context is given or
    # review.llm_token_budget is set, alongside whichever context.budget row runs (its own service: R3.2). The row lowers to
    # no key and is refused when neither flat key turns it on.
    Manifest('context.estimate.o200k', 'context.input_context', provide=('context.estimate',), enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, arrange_largest_number (D10): per-task Provider like the digit row, owning the arrange locator and the
    # arrange service (the service the digit row names: the two rows are never active together, R3.2); the service takes the
    # protocol, frame and SAM3 request helpers from the definition and keeps its own SharedSam3 and box_mask; takes no config
    Manifest('perception.locate.arrange', 'perception.locate_arrange', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L3 scene.locate, hang_mugs (D9): per-task Provider like the arrange row, owning the hang locator and the hang service; the
    # service takes the protocol, frame and SAM3 request helpers (box_mask included) from the definition and keeps its own
    # SharedSam3 (no bread fallback); takes no config
    Manifest('perception.locate.hang', 'perception.locate_hang', kind='perception', provide=('scene.locate',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 decision.prompt (E6): the frozen interaction contract's sections after the review teacher's base prompt (module
    # decision.prompt_llm_contract, function form), answered on the collect event prompt/sections and placed by the
    # definition's slot table (oeh_policy.decision.prompt_service). Active for every configuration, the default Provider
    # of every slot; lowers to no key. Its validator runs the definition's composition check.
    Manifest('decision.prompt.llm_contract', 'decision.prompt_llm_contract', provide=('decision.prompt',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG,
             on={'prompt/sections': 'sections'}),
    # decision.prompt under review.profile general: every slot, no section (the general prompt is whole, as in v0.1).
    Manifest('decision.prompt.general', 'decision.prompt_general', provide=('decision.prompt',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG,
             on={'prompt/sections': 'sections'}),
    # L3 scene.memory_evidence (F7): the stmem worker's box evidence (module perception.stmem_evidence, function form: the box
    # geometry memory applies, re-exported from stmem_geometry). Active exactly when stmem runs (mode review-stmem or
    # planner); lowers to no key; a composition naming it without stmem, or disabling it with stmem, is refused before start
    Manifest('perception.stmem', 'perception.stmem_evidence', kind='perception', provide=('scene.memory_evidence',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L6 memory.spatial (F7): what perception's stmem code asks of spatial memory (module memory.spatial, function form; the
    # memory LLM contract is the definition's). Same switch as perception.stmem, whose evidence it injects: the host refuses a
    # configuration where this row is active and no row provides scene.memory_evidence. Lowers to no key
    Manifest('memory.spatial', 'memory.spatial', inject=('scene.memory_evidence',), provide=('memory.spatial',),
             enabled='enabled', validate='validate_config', phase='backend', config_schema=NO_CONFIG),
    # L5 tool.schema (E7): the review teacher's tool, a waterfall of steps in the order the definition's step table declares
    # (oeh_policy.decision.tool_service), each a function-form row on the event tool/schema: the configuration mode's tool
    # (tool.schema.review, which provides the key), then the decision-refs, judgement and rescue-cell decorators. Each is
    # active for every configuration (its step is required; its decorator applies under the flat switch it always read) and
    # lowers to no key; each validator runs the definition's composition check.
    Manifest('tool.schema.review', 'decision.tool_review', provide=('tool.schema',), enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG, on={'tool/schema': 'tool'}),
    Manifest('tool.schema.decision_refs', 'decision.tool_decision_refs', enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG, on={'tool/schema': 'tool'}),
    Manifest('tool.schema.review_judgement', 'decision.tool_review_judgement', enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG, on={'tool/schema': 'tool'}),
    Manifest('tool.schema.review_rescue_cell', 'decision.tool_review_rescue_cell', enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG, on={'tool/schema': 'tool'}),
    Manifest('tool.schema.general_neutral', 'decision.tool_general_neutral', enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG, on={'tool/schema': 'tool'}),
    # L6 context.views (F8): the model views of context, projections a Consumer resolves by name through the collect event
    # context/views and the definition's view table (oeh_policy.context.views_service). This row is the first view Provider,
    # the scene metadata views scene-frame and frames-query (module context.context_views, function form). Active for every
    # configuration, it provides the key; it lowers to no key, and its validator runs the definition's composition check.
    Manifest('context.views.scene_metadata', 'context.context_views', provide=('context.views',), enabled='enabled',
             validate='validate_config', phase='backend', config_schema=NO_CONFIG, on={'context/views': 'views'}),
    # L3 scene.geometry_query (D11): planner's cached public geometry query (module perception.public_geometry_query, function
    # form), which context's tool, prompt and action executor reach through the definition
    # (oeh_policy.perception.geometry_query_definition). Active exactly when review.query_geometry is true; lowers to no key.
    # Its validator is validate_row (the composition check); the flat key's validate_config keeps its place in
    # contracts.validate_config, so a configuration's first error is what it was.
    Manifest('perception.public_geometry_query', 'perception.public_geometry_query', kind='perception',
             provide=('scene.geometry_query',), enabled='enabled', validate='validate_row', phase='backend',
             config_schema=NO_CONFIG),
    # L6 context.views (F9): the second view Provider, the bounded spatial memory snapshot spatial-snapshot (module
    # context.memory_context, function form). It listens on context/views and declares its view without providing the key
    # (the scene metadata row holds it). Active for every configuration; lowers to no key; its validator runs the
    # definition's composition check.
    Manifest('context.views.spatial_memory', 'context.memory_context', enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG, on={'context/views': 'views'}),
    # L6 context.views (F10): the third view Provider, the current scene images frame-manifest (module context.scene_images,
    # function form): a frame manifest's archived originals materialized as the model's image items. It listens on
    # context/views and declares its view without providing the key (the scene metadata row holds it). Active for every
    # configuration; lowers to no key; its validator runs the definition's composition check.
    Manifest('context.views.scene_images', 'context.scene_images', enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG, on={'context/views': 'views'}),
    # L6 context.views (F11): the fourth view Provider, the semantic plan semantic-snapshot and the decision's evidence slot
    # observation-evidence (module context.semmem_context, function form). It listens on context/views and declares its views
    # without providing the key (the scene metadata row holds it). Active for every configuration; lowers to no key; its
    # validator runs the definition's composition check.
    Manifest('context.views.semantic_memory', 'context.semmem_context', enabled='enabled', validate='validate_config',
             phase='backend', config_schema=NO_CONFIG, on={'context/views': 'views'}),
)

# Backends found on PYTHONPATH without an installed distribution (the node's launch environment puts
# python/oeh-backend-<name> first): row id -> manifest, filled by discover(); an activation holding a row removes it when
# disposed (adopt).
DISCOVERED = {}


def discover(row_id):
    """Register `oeh_backend_<name>` for the row `backend.<name>` when no entry point registered it. Returns None when the
    row is known (or now is), else why not: the package is not importable (not installed, not on PYTHONPATH). A package
    that exists but fails to import raises, so a broken backend is never reported as a missing one."""
    if not row_id.startswith('backend.') or row_id in {row.id for row in plugins()}:
        return None
    name = row_id[len('backend.'):]
    if ':' in name:  # load_backend's module:attr form: a class row
        module, attr = name.split(':', 1)
        if not all(part.isidentifier() for part in module.split('.')) or not attr.isidentifier():
            return f'{row_id!r} is not a backend row name'
        try:
            found = getattr(import_module(module), attr, None)
        except ModuleNotFoundError as exc:
            if exc.name != module and not module.startswith((exc.name or '') + '.'):
                raise
            return f'{module} is not importable'
        if found is None:
            return f'{module} has no {attr}'
        _one_form(module, import_module(module), class_entry=True)
        DISCOVERED[row_id] = class_row(name)
        return None
    if name == 'openwam' or not name.isidentifier():
        return f'{row_id!r} is not a backend row name'
    module = f'oeh_backend_{name}'
    try:
        imported = import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module and not (exc.name or '').startswith(module + '.'):
            raise  # the package exists; one of its own imports is missing
        return (f'no entry point {name!r} in the group {BACKEND_GROUP} and {module} is not importable: '
                f'pip install -e python/oeh-backend-{name}, or put python/oeh-backend-{name} on PYTHONPATH')
    # A package with BACKEND is load_backend's oeh_backend_<name>.BACKEND: a class row; one with build() a module row.
    class_contract = hasattr(imported, 'BACKEND')
    _one_form(module, imported, class_entry=class_contract)
    DISCOVERED[row_id] = class_row(name) if class_contract else backend_row(name, module, package='')
    return None


def _one_form(name, module, *, class_entry):
    """A backend module exports one form, the class (BACKEND, or the class load_backend's module:attr names) or the module
    contract (build() and the rest), never both: a resolver that takes one entry would silently drop the other's
    declarations. Refused before boot (docs/plugin-protocol.md R1.8). A distribution that needs both puts them in two
    modules."""
    if class_entry and hasattr(module, 'build'):
        raise ValueError(f'{name} exports both a backend class and a module contract (build); a backend module exports '
                         f'one form: put the function form in another module')


def plugins():
    return BUILTIN + external_backends() + tuple(DISCOVERED.values())


def adopt(activation, cfg):
    """The registry entries an activation of `cfg` holds (oeh_plugins Host `prepare`): the entry-point rows, read once and
    cached, and the backend row the configuration selects when it was discovered on PYTHONPATH. Validation discovers that row
    before any activation exists, so the activation adopts it: when the last live activation holding an entry is disposed,
    the entry goes (the cache is cleared, the row leaves DISCOVERED), and the registry is what it was before the
    configuration was composed (docs/plugin-protocol.md R2.6, R4.1). A later validation or select discovers it again."""
    activation.hold('entry_points', external_backends.cache_clear)
    external_backends()
    from ..backends import selected_id
    row_id = selected_id(cfg)
    why = discover(row_id)
    if why is None and row_id in DISCOVERED:
        activation.hold(f'discovered:{row_id}', lambda: DISCOVERED.pop(row_id, None))
