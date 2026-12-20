"""The decision.prompt rendering matrix (E6): stub runtimes over every configuration switch the review teacher's prompt
sections read, rendered by oeh_policy.context.context_controller.initial_prompt. Imports nothing that the trunk before E6
lacks, so the same matrix renders on both trees (the pinned digests in test_decision_prompt.py were computed on the trunk
ac10d2d83, where the chain was hard-coded).

    PYTHONPATH=<tree>/python/oeh-*... python -c 'import prompt_matrix; print(prompt_matrix.summary())'

The runtime is the one test_configured_execution_prompt.py stubs (configuration, ReviewMethod, contract benchmark), plus the
notes a runtime loads from its notes store (has_v2_experience reads runtime.notes).
"""
from __future__ import annotations

import copy
import hashlib
from itertools import product
from types import SimpleNamespace

MODES = ('review', 'review-stmem', 'planner')
BENCHMARKS = ('robodojo', 'libero')
TIMING = (False, True)  # review.call_seconds and review.hold_reserve_s given: response timing (review-stmem / planner, RoboDojo)
POLICIES = ('absent', 'reset-policy', {'policy': 'reset-policy'}, {'policy': 'reset-policy', 'enforce_budget': False})
TIMEOUTS = ('absent', 150, None)  # review.teacher.request_timeout_s; null: the token-controlled turn
NOTES = (False, True)  # a v2 note in the runtime's store: the q2-experience section
FLAGS = ('decision_refs', 'judgement', 'rescue_cell', 'rescue_progress')
FLAG_SETS = tuple(product((False, True), repeat=len(FLAGS)))
V2_NOTES = {'notes': [{'schema': 'oeh.task_note.v2', 'task': 'synthetic'}]}


def runtime(mode, benchmark, timing, policy, timeout, notes, flags):
    from oeh_policy.review import ReviewMethod
    teacher = {}
    if policy != 'absent':
        teacher['context_policy'] = copy.deepcopy(policy)
    if timeout != 'absent':
        teacher['request_timeout_s'] = timeout
    review = {'limits': {}, 'teacher': teacher}
    if timing:
        review.update(call_seconds=90, hold_reserve_s=12)
    for name, on in zip(FLAGS, flags):
        if on:
            review[name] = {'socket': '/tmp/oeh-progress.sock'} if name == 'rescue_progress' else True
    cfg = {'mode': mode, 'review': review,
           'action_limits': {'frame': 'env_relative_world', 'quaternion': 'wxyz',
                             'left_xyz_bounds': [[-1., 1.]] * 3, 'right_xyz_bounds': [[-1., 1.]] * 3}}
    return SimpleNamespace(cfg=cfg, method=ReviewMethod(cfg), contract=SimpleNamespace(benchmark=benchmark),
                           episode_id='synthetic-decision-prompt', final_home_steps=None,
                           notes=copy.deepcopy(V2_NOTES) if notes else None)


def cases():
    """(key, runtime) for every combination of every switch above."""
    for combination in product(MODES, BENCHMARKS, TIMING, POLICIES, TIMEOUTS, NOTES, FLAG_SETS):
        *head, flags = combination
        key = '|'.join(map(str, (*head, ''.join('01'[flag] for flag in flags))))
        yield key, runtime(*combination)


def render(runtime_):
    from oeh_policy.context.context_controller import initial_prompt
    return initial_prompt(runtime_)


def digests() -> dict:
    """key -> sha256 of the rendered prompt."""
    return {key: hashlib.sha256(render(r).encode()).hexdigest() for key, r in cases()}


def aggregate(found: dict) -> str:
    """One sha256 over every case's key and digest, in key order."""
    return hashlib.sha256(''.join(f'{key}={found[key]}\n' for key in sorted(found)).encode()).hexdigest()


def summary():
    found = digests()
    return len(found), aggregate(found)


# --- frozen compositions: validated configurations, frozen, reloaded through the host, rendered

GUARD = {'enforce': True, 'hold_grip': True, 'grip_note': True, 'even_eef': True}  # test_review_rescue_cell.GUARD
CODEX = {'api': 'codex_app_server', 'max_attempts': 1, 'codex_accounts_file': '/fixture/unused-noauth'}


def _base(root):
    """conftest.config + test_review_mode.review_config (mode review, the Responses transport), under `root`."""
    from oeh_policy.contracts import file_digest
    root.mkdir(parents=True, exist_ok=True)
    identity = root / 'fixture-identity'
    identity.write_text('synthetic fixture; no model weights')
    key = root / 'secrets' / 'openai.env'
    key.parent.mkdir(exist_ok=True)
    key.write_text('OPENAI_API_KEY=sk-test-FIXTUREKEY-0123456789\n')
    return {'schema': 'oeh.policy.v1', 'mode': 'review', 'embodiment': 'dual_arm_ee16', 'repository': str(root),
            'kernel': str(root / 'oeh'), 'output': str(root / 'attempt'), 'model_id': 'synthetic-vla',
            'checkpoint_sha256': 'a' * 64, 'normalization_sha256': 'b' * 64,
            'identity_files': {str(identity): file_digest(identity)}, 'max_chunk_steps': 4, 'native_step_limit': 50,
            'wall_seconds': 30, 'decision_seconds': 5, 'gripper_state_semantics': 'previous_command', 'data_kind': 'synthetic',
            'action_limits': {'frame': 'env_relative_world', 'quaternion': 'wxyz', 'left_xyz_bounds': [[-1, 1]] * 3,
                              'right_xyz_bounds': [[-1, 1]] * 3},
            'review': {'call_seconds': 3, 'hold_reserve_s': 1, 'teacher_max_wait_s': 30, 'turn_seconds': 200,
                       'task': 'classify_objects',
                       'teacher': {'model': 'synthetic-teacher', 'reasoning_effort': 'high', 'api_key_file': str(key),
                                   'base_url': 'http://127.0.0.1:9/v1', 'request_timeout_s': 10, 'max_attempts': 1,
                                   'retry_delays_s': [0], 'prices_usd_per_million': {'input': 10, 'cached_input': 1,
                                                                                     'output': 50}}}}


def _codex(cfg, **teacher):
    for key in ('api_key_file', 'base_url', 'prices_usd_per_million'):
        cfg['review']['teacher'].pop(key, None)
    cfg['review']['teacher'].update(CODEX, **teacher)
    return cfg


def _store(root):
    """A sealed v2 notes store with one note of the configuration's task (test_flywheel_notes_store.v2_store)."""
    import json
    from oeh_policy import notes_store
    store = root / 'store'
    store.mkdir()
    note = {'task': 'classify_objects', 'signature': 'Fingers close early.', 'instead': 'Check the measured pose.',
            'evidence': 'One recorded attempt.', 'status': 'active', 'layout': None, 'source_attempt': None,
            'written_utc': '2026-10-22T00:00:00Z', 'schema': 'oeh.task_note.v2', 'preconditions': 'Near the item.',
            'verification': 'Read the next measured pose.', 'not_applicable': 'When nothing is held.',
            'epistemic_status': 'hypothesis'}
    (store / 'notes.jsonl').write_bytes(notes_store._line(note))
    (store / 'audit.json').write_text(json.dumps({'schema': 'oeh.notes.audit.v2', 'evidence': {'assets': []}}))
    (store / 'store.json').write_text(json.dumps({'schema': 'oeh.notes_store.v2'}))
    return {'mode': 'read_only', 'path': str(store), 'sha256': notes_store.seal_store(store), 'scope': 'task'}


def compositions(root):
    """name -> raw configuration (mode review) for each section switch a validated mode-review configuration can turn on,
    alone and together, with each transport the switches admit."""
    found = {}

    def add(name, cfg):
        found[name] = cfg

    add('responses', _base(root / 'responses'))
    add('codex', _codex(_base(root / 'codex')))
    add('codex-null-timeout', _codex(_base(root / 'codex-null'), request_timeout_s=None))
    add('codex-reset-policy', _codex(_base(root / 'codex-reset'), context_policy='reset-policy'))
    add('codex-staged-reset', _codex(_base(root / 'codex-staged'),
                                     context_policy={'policy': 'reset-policy', 'input_limit': 50000}))
    add('codex-staged-optout', _codex(_base(root / 'codex-optout'),
                                      context_policy={'policy': 'reset-policy', 'input_limit': 50000, 'enforce_budget': False}))
    for api in ('anthropic_messages', 'claude_code', 'openai_chat'):
        add(api, _api(_base(root / api), api))
    judged = _base(root / 'judged')
    judged['review'].update(judgement=True)
    add('judgement', judged)
    rescued = _base(root / 'rescued')
    rescued['review'].update(judgement=True, rescue_cell=True, guard=dict(GUARD))
    add('rescue-cell', rescued)
    progress = _base(root / 'progress')
    progress['review'].update(judgement=True, rescue_cell=True, guard=dict(GUARD),
                              rescue_progress={'socket': '/tmp/oeh-progress.sock'})
    add('rescue-progress', progress)
    noted = _base(root / 'noted')
    noted['review'].update(notes_store=_store(root / 'noted'))
    add('notes-v2', noted)
    referred = _base(root / 'referred')
    referred['review'].update(notes_store=_store(root / 'referred'), decision_refs=True)
    add('notes-v2-decision-refs', referred)
    every = _codex(_base(root / 'every'), request_timeout_s=None, context_policy='reset-policy')
    every['review'].update(judgement=True, rescue_cell=True, guard=dict(GUARD),
                           rescue_progress={'socket': '/tmp/oeh-progress.sock'}, notes_store=_store(root / 'every'),
                           decision_refs=True)
    add('every-switch', every)
    return found


def _api(cfg, api):
    teacher = cfg['review']['teacher']
    if api == 'anthropic_messages':
        teacher.update(api=api, base_url='http://127.0.0.1:9', reasoning_effort='high')
    elif api == 'claude_code':
        for key in ('api_key_file', 'base_url', 'prices_usd_per_million'):
            teacher.pop(key, None)
        teacher.update(api=api, claude_accounts_file='/fixture/unused-claude')
    else:
        teacher.update(api=api)
    return cfg


def frozen_runtime(raw):
    """validate_config(raw), written as a frozen file is and loaded again through the host, then the runtime parts the
    prompt reads: the configuration, the RoboDojo contract, its method, the notes the store holds."""
    import copy as _copy
    import json
    from oeh_policy.contracts import validate_config
    from oeh_policy.runtime import RoboDojoContract
    frozen = json.dumps(validate_config(_copy.deepcopy(raw)), sort_keys=True)
    cfg = validate_config(json.loads(frozen))
    notes = None
    if 'notes_store' in cfg['review']:
        from oeh_policy import notes_store
        notes = notes_store.load_store(cfg['review']['notes_store']['path'], cfg['review']['notes_store']['sha256'])
    contract = RoboDojoContract()
    return SimpleNamespace(cfg=cfg, method=contract.make_method(cfg), contract=contract, notes=notes,
                           episode_id='synthetic-decision-prompt', final_home_steps=None)


def composition_digests(root) -> dict:
    """name -> sha256 of the prompt of each frozen composition (compositions(root))."""
    return {name: hashlib.sha256(render(frozen_runtime(raw)).encode()).hexdigest()
            for name, raw in compositions(root).items()}
