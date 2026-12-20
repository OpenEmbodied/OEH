"""The tool.schema rendering matrix (E7): stub runtimes over every configuration switch the review teacher's tool reads,
rendered by oeh_policy.context.action_contract.runtime_tool. Imports nothing that the trunk before E7 lacks, so the same
matrix renders on both trees (the pinned digests in test_tool_schema.py were computed on the trunk c03ed44c7, where the
decorators were a hard-coded chain).

    PYTHONPATH=<tree>/python/oeh-*... python -c 'import tool_matrix; print(tool_matrix.summary())'

A case's digest is the sha256 of the tool as a transport serializes it (json.dumps, keys in insertion order, so a changed
key order is a changed digest), or of the exception the tree raised for it ('raise <type>: <message>'): a combination the
validators refuse still renders on both trees alike, so the matrix pins which decorators apply under which switches, in
which order, and where they fail.

Which switches: the four decorator steps' (review.decision_refs, review.judgement, review.rescue_cell and, inside the
rescue cell's decorator, review.rescue_progress, review.takeover_program and its observed_only, review.rescue_auto.model,
review.rescue_skills model cells, review.rescue_cell_rows), over the configuration modes' own tools (mode review with three
arm layouts; review-stmem and planner with the task tree, the context policy, the planner code, the python cells, the
geometry query and, under planner, the active view).
"""
from __future__ import annotations

import copy
import hashlib
import json
from itertools import product
from types import SimpleNamespace

FLAGS = ('decision_refs', 'judgement', 'rescue_cell', 'rescue_progress')
FLAG_SETS = tuple(product((False, True), repeat=len(FLAGS)))
# what review_rescue_cell.decorate_tool reads besides its switch: takeover_program (and its observed_only),
# rescue_auto.model, rescue_skills model cells, rescue_cell_rows
TAKEOVER = ('absent', 'observed_only', 'recipe')
RESCUE_EXTRAS = tuple(product(TAKEOVER, (False, True), (False, True), ('default', 8)))
DEFAULT_EXTRAS = ('absent', False, False, 'default')
# mode review: the gen72 review tool, by the method's arms and gripper
METHODS = {'two-arm': (('left', 'right'), True), 'one-arm': (('right',), True), 'no-gripper': (('left', 'right'), False)}
# review-stmem and planner: what the configuration mode's own tool reads (context.action_contract._runtime_tool)
TREES = (False, True)  # semmem.policy task-tree: the hierarchical memory tool
POLICIES = ('absent', 'reset-policy', 'staged')  # review.teacher.context_policy; staged is stage-reset-v1 (context control)
ON_OFF = (False, True)
LOCATE_BLOCK = {'enabled': True, 'primitives': ['locate'], 'model_cells': True}


def runtime(mode, method, base, flags, extras):
    """A stub runtime: the configuration, and the method's arms and gripper (what the tool reads of a runtime)."""
    tree, policy, active_view, code, cells, geometry = base
    teacher = {}
    if policy == 'reset-policy':
        teacher.update(api='codex_app_server', context_policy='reset-policy')
    elif policy == 'staged':
        teacher.update(api='codex_app_server', context_policy={'policy': 'reset-policy', 'input_limit': 50000})
    review = {'limits': {}, 'teacher': teacher}
    for name, on in zip(FLAGS, flags):
        if on:
            review[name] = {'socket': '/tmp/oeh-progress.sock'} if name == 'rescue_progress' else True
    takeover, auto, skills, rows = extras
    if takeover != 'absent':
        review['takeover_program'] = {'observed_only': True} if takeover == 'observed_only' else {}
    if auto:
        review['rescue_auto'] = {'model': True}
    if skills:
        review['rescue_skills'] = copy.deepcopy(LOCATE_BLOCK)
    if rows != 'default':
        review['rescue_cell_rows'] = rows
    for key, on in (('planner_code', code), ('planner_python_cells', cells), ('query_geometry', geometry)):
        if on:
            review[key] = True
    cfg = {'mode': mode, 'review': review}
    if tree:
        cfg['semmem'] = {'policy': 'task-tree'}
    if active_view:
        cfg['active_view'] = {}
    arms, gripper = METHODS[method]
    return SimpleNamespace(cfg=cfg, method=SimpleNamespace(arms=arms, gripper=gripper))


def _extras(flags):
    return RESCUE_EXTRAS if flags[FLAGS.index('rescue_cell')] else (DEFAULT_EXTRAS,)


def cases():
    """(key, runtime) for every case: mode review over three arm layouts, every flag set and, with the rescue cell, every
    combination of what its decorator reads; review-stmem and planner over every base switch and every flag set."""
    no_base = (False, 'absent', False, False, False, False)
    for method, flags in product(METHODS, FLAG_SETS):
        for extras in _extras(flags):
            yield _key('review', method, no_base, flags, extras), runtime('review', method, no_base, flags, extras)
    for mode in ('review-stmem', 'planner'):
        views = ON_OFF if mode == 'planner' else (False,)
        for base in product(TREES, POLICIES, views, ON_OFF, ON_OFF, ON_OFF):
            for flags in FLAG_SETS:
                yield (_key(mode, 'two-arm', base, flags, DEFAULT_EXTRAS),
                       runtime(mode, 'two-arm', base, flags, DEFAULT_EXTRAS))


def _key(mode, method, base, flags, extras):
    bits = lambda values: ''.join('01'[bool(v)] for v in values)  # noqa: E731
    tree, policy, active_view, code, cells, geometry = base
    return '|'.join(map(str, (mode, method, bits((tree,)), policy, bits((active_view, code, cells, geometry)), bits(flags),
                              *extras)))


def render(runtime_):
    from oeh_policy.context.action_contract import runtime_tool
    return runtime_tool(runtime_)


def outcome(runtime_) -> str:
    """The tool as a transport serializes it (insertion order), or the exception it raised."""
    try:
        return json.dumps(render(runtime_))
    except Exception as exc:  # noqa: BLE001 - an outcome like any other: both trees must raise the same
        return f'raise {type(exc).__name__}: {exc}'


def digests() -> dict:
    """key -> sha256 of the case's outcome."""
    return {key: hashlib.sha256(outcome(r).encode()).hexdigest() for key, r in cases()}


def aggregate(found: dict) -> str:
    """One sha256 over every case's key and digest, in key order."""
    return hashlib.sha256(''.join(f'{key}={found[key]}\n' for key in sorted(found)).encode()).hexdigest()


def summary():
    found = digests()
    return len(found), len(set(found.values())), aggregate(found)


# --- frozen compositions: validated mode-review configurations, frozen, reloaded through the host, rendered as the tool.
# decision.prompt's (prompt_matrix.compositions: five transports, the prompt switches, judgement, rescue cell, rescue
# progress, decision refs), plus what the rescue cell's decorator reads.

TRUTH = {'objects': ['cup'], 'scene': True}
MODEL_SKILLS = {'enabled': True, 'primitives': ['move_to', 'set_opening'], 'model_cells': True, 'truth_in_cell': True}


def compositions(root):
    """name -> raw configuration: prompt_matrix.compositions(root), then the rescue cell with its row budget, with
    rescue_auto's model trigger, with model-callable rescue skills, and under a takeover program (with and without the
    truth), and every tool switch together."""
    import prompt_matrix
    found = prompt_matrix.compositions(root)

    def rescued(name, **review):
        cfg = prompt_matrix._base(root / name)
        cfg['review'].update(judgement=True, rescue_cell=True, guard=dict(prompt_matrix.GUARD), **review)
        found[name] = cfg
        return cfg

    rescued('rescue-rows', rescue_cell_rows=8)
    rescued('rescue-auto-model', sim_truth=dict(TRUTH), rescue_auto={'model': True})
    rescued('rescue-skills-model', sim_truth=dict(TRUTH), rescue_skills=copy.deepcopy(MODEL_SKILLS))
    rescued('takeover', sim_truth=dict(TRUTH), rescue_skills=copy.deepcopy(MODEL_SKILLS), rescue_cell_rows=32,
            takeover_program={'budget_steps': 32})
    rescued('takeover-observed-only', rescue_cell_rows=32,
            rescue_skills={**copy.deepcopy(MODEL_SKILLS), 'primitives': ['move_to'], 'truth_in_cell': False},
            takeover_program={'observed_only': True, 'advisory': True, 'budget_steps': 32,
                              'triggers': {'truth': [], 'start': False}})
    every = rescued('every-tool-switch', sim_truth=dict(TRUTH), rescue_skills=copy.deepcopy(MODEL_SKILLS),
                    rescue_cell_rows=32, takeover_program={'budget_steps': 32},
                    rescue_progress={'socket': '/tmp/oeh-progress.sock'}, decision_refs=True)
    every['review']['notes_store'] = prompt_matrix._store(root / 'every-tool-switch')
    return found


def composition_digests(root) -> dict:
    """name -> sha256 of the tool of each frozen composition (compositions(root)), as a transport serializes it."""
    import prompt_matrix
    return {name: hashlib.sha256(json.dumps(render(prompt_matrix.frozen_runtime(raw))).encode()).hexdigest()
            for name, raw in compositions(root).items()}
