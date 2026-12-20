"""Actual-Kernel planner harness for exp/flywheel-rescue cell tests.

The same composition as MooNightXu's test_production_teacher_actual_cell_dispatch_kernel_and_lifecycle:
controlled primary (scripted answers validated against the real output schema), fixture perception,
real Runtime/TeacherBrain/Context/Kernel. Controlled fixtures are not Native or task-success proof.
"""
import copy
import json
import threading
from types import SimpleNamespace


CHECK = '''{"task_progress":{"verified_completed":[],"currently_attempting":"transport primitive","remaining":["verify"]},
        "current_subgoal":"transport primitive","execution_status":"not_started" if state["native_step"]==0 else "progressing",
        "execution_evidence":"Public EEF and matching receipt; physical effect unknown.",
        "expected_next_intent":"bounded motion","predicted_next_intent":"bounded motion",
        "intent_status":"uncertain","intent_evidence":"No semantic success inference."}'''


def hold(runtime, first=False):
    from test_planner_mode import assessment
    return {'request_id': runtime.review.packet['request_id'], 'mode': 'hold', 'steps': 1,
            'reason': 'Explicit next primary hold.', 'candidate_id': None, 'assessment': assessment(first=first),
            'edit': None, 'target': None}


class Planner:
    """script(number, runtime, binding) -> action for primary call `number` (1-based); None closes the peer."""

    def __init__(self, tmp_path, config, observation, backend, monkeypatch, script, **review):
        from oeh_policy import stmem_runtime
        from oeh_policy.runtime import Runtime
        from oeh_policy.robodojo_clock import RoboDojoClock
        from oeh_policy.perception.stmem_perception import PerceptionWorker
        from test_multiview import FakeModels, capture
        from test_review_mode import review_config
        from test_task_tree_runtime import text_packages, mutation
        from test_task_tree import prepare
        models, captured = FakeModels(), capture(); cal = tmp_path/'camera.json'
        cal.write_text(json.dumps({'cam_head': {**captured['views'][0]['calibration'], 'source': 'observation'}}))
        cfg = review_config(config, tmp_path, 'http://127.0.0.1:9/v1')
        cfg.update(mode='planner', wall_seconds=60, semmem={'policy': 'hierarchical-policy'},
            stmem={**models.cfg, **{key: '/fixture' for key in ('python', 'da3_checkpoint', 'sam3_checkpoint')},
                'calibration_file': str(cal), 'camera': 'cam_head', 'labels': ['charger'], 'perception_seconds': .5})
        native_limit = review.pop('native_step_limit', None)
        if native_limit is not None:
            cfg['native_step_limit'] = native_limit
        cfg['review'].update(planner_code=True, planner_python_cells=True,
            idle_wait={'protocol': 'oeh.planner-wait.v1', 'poll_seconds': 20}, **review)
        cfg['review']['teacher'].update(api='codex_app_server', max_attempts=1, codex_accounts_file='/fixture/unused-noauth',
            context_policy={'policy': 'reset-policy', 'input_limit': 50000, 'soft_ratio': .01, 'enforce_budget': False})
        original = stmem_runtime.SpatialWorkerClient
        class Spatial(original):
            async def start(self): self.worker = PerceptionWorker({**models.cfg, 'labels': ['charger']}, self.directory/'perception', models)
            async def request(self, payload, timeout): return self.worker.process(payload)
            async def read_snapshot(self):
                value = await super().read_snapshot(); value['perception'] = 'available'; return value
        monkeypatch.setattr(stmem_runtime, 'SpatialWorkerClient', Spatial)
        harness = self
        class Primary:
            def __init__(self): self.bodies = []; self.closed = threading.Event(); self.generation = 0
            def preflight(self): return {'status': 'controlled_no_provider'}
            def reset_context(self): self.generation += 1
            def close(self): self.closed.set()
            def create(self, body):
                self.bodies.append(copy.deepcopy(body)); number = len(self.bodies); update = None
                if number == 1:
                    packages = text_packages(body)+[json.loads(v['text']) for v in body['input']
                        if v.get('type') == 'text' and v.get('text', '').startswith('{')]
                    sem = [v['semantic_context'] for v in packages if 'semantic_context' in v][-1]
                    self.binding = {'node_id': 'current', 'revision': sem['revision']+1}
                    update = mutation([prepare()])
                action = script(number, harness.runtime)
                if action is None:
                    while not self.closed.wait(.01): pass
                    raise RuntimeError('controlled peer intentionally closed')
                answer = dict(action=action, memory_update=None, memory_query=[], stmem_working_set=None,
                    semmem_update=update, task_binding=self.binding, after_action=[])
                from jsonschema import validate
                validate(answer, body['output_schema'])
                return {'id': 'controlled-'+str(number), 'codex': {'thread_id': 'controlled-'+str(self.generation)},
                    'usage': {'input_tokens': 100, 'output_tokens': 20}, 'output': [{'type': 'function_call',
                        'name': 'robodojo_execute', 'call_id': 'primary-'+str(number), 'arguments': json.dumps(answer)}]}, []
        self.primary = Primary(); self.runtime = Runtime(cfg, backend, teacher_model=self.primary)
        self.sim = SimpleNamespace(_sim_step_counter=0, physics_dt=.04)
        self.clock = RoboDojoClock(SimpleNamespace(sim=self.sim))
        observation['vision'] = {v['camera']: {'color': v['rgb'], 'stmem_calibration': v['calibration']}
                                 for v in captured['views']}
        self.observation = observation

    async def observe(self):
        self.observation['simulation_clock'] = self.clock.sample(); await self.runtime.update_obs(self.observation)

    async def start(self):
        await self.runtime.start(); await self.observe()

    async def execute(self, rows):
        runtime, observation = self.runtime, self.observation
        row = rows[0]; ticket = await runtime.before_action(row)
        observation['state'].update(copy.deepcopy(row)); self.sim._sim_step_counter += 1
        await runtime.after_action(ticket, row, observation['state'], False, simulation_clock=self.clock.sample())
        for view in observation['vision'].values(): view['stmem_calibration']['capture_sequence'] += 1
        await self.observe()

    async def close(self):
        await self.runtime.close('controlled_CPU_end')
        owner = getattr(self.runtime.teacher, '_planner_cell_owner', None)
        if owner is not None: assert not owner.cells.process.is_alive()
