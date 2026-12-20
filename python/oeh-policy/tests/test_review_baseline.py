"""Mode review is the gen72 Review (R08, r2-gen-5090): its prompt, tool, packet and refusals, pinned to what R08 sealed.

experiments/review-ladder/equivalence replays R08's 72 episodes byte for byte; these pins hold the same per commit without
its data. A level above L0 only adds to them: the last tests pin that the additions are additions.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from oeh_policy import review
from oeh_policy.contracts import encoded
from oeh_policy.review import tool_spec
from oeh_policy.review_guard import ReviewGuard
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import prompt_text, runtime_prompt, runtime_tool

from test_review_guard import BOUNDS, EXAMPLE
from test_review_mode import ChunkBackend, FakeTeacher, assessment, empty_fields, review_config, run_decisions

R08_PROMPT = '9e99e755018d47e00b7fa9667f6793a3ce06833dd096b8a3998451bbff51c452'  # teacher/prompt.md of every R08 episode
R08_TOOL = '3bc76aeeec703eddbf6115ced9c4ec8af145057df30829c245bcfa159420a5b1'  # teacher/tool.json
KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
SOCKET = {'socket': '/nonexistent/locate.sock'}
LEVELS = {'L1': {'judgement': True}, 'L2': {'judgement': True, 'rescue_cell': True},
          'L3': {'judgement': True, 'rescue_cell': True, 'rescue_progress': SOCKET}}


def stub(mode='review', **review_keys):
    return SimpleNamespace(cfg={'mode': mode, 'review': {'teacher': {}, **review_keys}},
                           contract=SimpleNamespace(benchmark='robodojo', review_cameras=('head', 'left', 'right')),
                           method=SimpleNamespace(arms=('left', 'right'), gripper=True), episode_id='episode')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_the_prompt_and_tool_are_r08s_bytes():
    assert sha(prompt_text(None, 'robodojo', review=True).encode()) == R08_PROMPT
    assert sha(encoded(tool_spec())) == R08_TOOL


def test_a_runtime_in_mode_review_adds_nothing():
    runtime = stub()
    assert runtime_prompt(runtime) == prompt_text(None, 'robodojo', review=True)
    assert runtime_tool(runtime) == tool_spec()
    assert 'description' not in runtime_tool(runtime)['parameters']['properties']['steps']


def test_the_other_modes_keep_their_contract():
    prompt = runtime_prompt(stub('review-stmem'))
    assert prompt != prompt_text(None, 'robodojo', review=True) and 'Active execution contract' in prompt
    tool = runtime_tool(stub('review-stmem'))
    steps = tool['parameters']['properties']['action']['anyOf'][0]['properties']['steps']
    assert 'Excess positive steps are truncated' in steps['description']


def answer(steps):
    packet = {'request_id': 'r', 'decision': 1, 'task_started': True, 'remaining_steps': 100,
              'student_proposal': {'rows': 32}}
    return {'request_id': 'r', 'mode': 'student', 'steps': steps, 'reason': 'Go.', 'assessment': assessment(),
            'edit': None, 'target': None}, packet


def test_over_the_cap_is_refused_in_review_and_clipped_elsewhere():
    response, packet = answer(33)
    with pytest.raises(ValueError, match='student takes 1-32 steps'):
        review.validate_teacher_response(response, packet, review.DEFAULT_LIMITS, reject_over_cap=True)
    assert review.validate_teacher_response(response, packet, review.DEFAULT_LIMITS)['steps'] == 32


def test_the_guard_says_r08s_rule_text():
    cfg = {**EXAMPLE, 'even_eef': True, 'full_chunk': True, 'min_student_steps': 8}
    baseline = ReviewGuard(cfg, 32, BOUNDS, baseline_text=True)._sentences
    assert 'at most 2 cm and 0.1 rad per row' in baseline()['even_eef']
    assert 'prepared-leaf' not in baseline()['full_chunk'] and 'prepared-leaf' not in baseline()['min_student_steps']
    assert 'prepared-leaf' in ReviewGuard(cfg, 32, BOUNDS)._sentences()['full_chunk']


@KERNEL
async def test_the_packet_has_no_added_field_and_no_record_events(config, observation, tmp_path):
    def script(packet, body):
        return {'request_id': packet['request_id'], 'mode': 'student', 'steps': 4, 'reason': 'go', **empty_fields(packet),
                'assessment': assessment(first=not packet['task_started'])}
    teacher = FakeTeacher([script])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=30), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 3)
    finally:
        await runtime.close()
        teacher.close()
    packets = [teacher.latest_packet(body) for body in teacher.requests]
    assert packets and not any({'finish_budget', 'student_instruction', 'correction_state', 'rescue_cell'} & set(p) for p in packets)
    kinds = {json.loads(line)['kind'] for line in Path(config['output'], 'events.jsonl').read_text().splitlines()}
    assert not kinds & {'finish_budget_decision', 'context_module_tokens', 'module_model_usage', 'task_operation',
                        'teacher_steps_truncated', 'review_judgement'}


@pytest.mark.parametrize('level', LEVELS)
def test_a_level_appends_to_the_prompt_and_only_adds_to_the_tool(level):
    runtime = stub(**copy.deepcopy(LEVELS[level]))
    base = prompt_text(None, 'robodojo', review=True)
    assert runtime_prompt(runtime).startswith(base) and runtime_prompt(runtime) != base
    tool = runtime_tool(runtime)
    params, original = tool['parameters'], tool_spec()['parameters']
    added = {'judgement'} | ({'rescue'} if 'rescue_cell' in LEVELS[level] else set())
    assert set(params['properties']) - set(original['properties']) == added
    assert params['required'] == original['required'] + sorted(added, key=['judgement', 'rescue'].index)
    if 'rescue_cell' in LEVELS[level]:
        assert params['properties']['mode']['enum'] == original['properties']['mode']['enum'] + ['rescue']
        assert 'the rows the cell may use, 1..' in params['properties']['steps']['description']
        params = copy.deepcopy(params)
        params['properties']['mode']['enum'].remove('rescue')
        del params['properties']['steps']['description']
    for name, schema in original['properties'].items():
        assert params['properties'][name] == schema
    assert {key: value for key, value in tool.items() if key != 'parameters'} == {
        key: value for key, value in tool_spec().items() if key != 'parameters'}


CHILD = """
import json, os
from pathlib import Path
NAMES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
if __name__ == '__mp_main__':
    # write then rename: the parent waits for the file to exist and then closes this worker, so a plain write_text
    # could leave it empty (seen once in CI)
    partial = Path(os.environ['SEEN'] + '.partial')
    partial.write_text(json.dumps({name: os.environ.get(name) for name in NAMES}))
    partial.replace(os.environ['SEEN'])
if __name__ == '__main__':
    import sys, time
    from oeh_policy.code_execution.planner_cells import METHODS, PlannerCells, RESCUE_LOCATE_METHODS, RESCUE_METHODS
    for tag, methods in (('rescue', RESCUE_METHODS), ('locate', RESCUE_LOCATE_METHODS), ('planner', METHODS)):
        os.environ['SEEN'] = str(Path(sys.argv[1]) / tag)
        cells = PlannerCells(Path(sys.argv[1]) / (tag + '-worker'), enabled=True, line_budget=1000, cpu_seconds=2,
                             memory_bytes=256 * 1024 * 1024, methods=methods)
        assert os.environ['OPENBLAS_NUM_THREADS'] == '64' and 'OMP_NUM_THREADS' not in os.environ
        deadline = time.monotonic() + 60
        while not Path(os.environ['SEEN']).exists() and time.monotonic() < deadline:
            time.sleep(.05)
        cells.close('done')
"""


def test_a_rescue_worker_imports_with_one_thread_per_pool_and_the_host_and_planner_keep_theirs(tmp_path):
    """The worker is a spawn child re-importing the policy server's main. Its library pools, sized for the node, spun it
    past its process-wide CPU limit in about a second: 26 of the first 28 model-written cells died of it."""
    script = tmp_path / 'server_main.py'
    script.write_text(CHILD)
    env = {key: value for key, value in os.environ.items() if not key.endswith('_NUM_THREADS')}
    env.update(OPENBLAS_NUM_THREADS='64', PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, str(script), str(tmp_path)], env=env, check=True, timeout=180)
    for tag in ('rescue', 'locate'):
        assert set(json.loads((tmp_path / tag).read_text()).values()) == {'1'}
    planner = json.loads((tmp_path / 'planner').read_text())
    assert planner['OPENBLAS_NUM_THREADS'] == '64' and planner['OMP_NUM_THREADS'] is None
