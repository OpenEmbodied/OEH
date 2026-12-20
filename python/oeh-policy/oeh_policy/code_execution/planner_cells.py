"""Persistent Python cells with JSON-only typed primitive requests.

This worker owns computation, never motion/model/Memory authority. Restrictions
are a policy-language boundary, NOT an OS security sandbox. Host admission and
receipts remain mandatory. Native simulator objects never enter this process.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

PROTOCOL = 'oeh.planner-python-cell.v1'
MAX_WIRE = 65536
METHODS = frozenset(('public_state', 'eef_target', 'hold'))
# exp/flywheel-rescue (b): read-only public-RGB measurement, allowed only when its switch adds it.
LOCATE_METHODS = METHODS | frozenset(('locate',))
# Review ladder L2 (oeh_policy.review_rescue_cell): the RescueApi of a review rescue cell.
RESCUE_METHODS = frozenset(('state', 'eef_target', 'hold'))
# Review ladder L3 (oeh_policy.review_progress): the same with read-only `locate`.
RESCUE_LOCATE_METHODS = RESCUE_METHODS | frozenset(('locate',))
ATTRIBUTES = METHODS | frozenset(('append', 'get', 'copy', 'items', 'keys', 'values'))
FORBIDDEN = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal,
             ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)


# A spawn child re-imports the host's main module, and with it the host's numeric libraries. Left at the host's size
# their thread pools spin past the worker's process-wide CPU rlimit within a second, and the kernel kills it (SIGKILL,
# reproduced with the policy server's main module). The rescue worker's libraries get one thread each.
_ONE_THREAD = {name: '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                      'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}


class WorkerExited(RuntimeError):
    """Computation actor died; host alone determines Native delivery status."""


def encode(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(raw) > MAX_WIRE:
        raise ValueError('cell JSON exceeds bounded IPC size')
    return raw


def validate_source(source, methods=METHODS):
    attributes = ATTRIBUTES | methods
    if not isinstance(source, str) or not 1 <= len(source.encode()) <= 16384:
        raise ValueError('bounded nonempty Python cell required')
    tree = ast.parse(source, filename='<planner-cell>', mode='exec')
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN):
            raise ValueError('unsupported cell syntax: '+type(node).__name__)
        for name in ('id', 'arg', 'name', 'attr'):
            value = getattr(node, name, None)
            if isinstance(value, str) and value.startswith('_'):
                raise ValueError('private/introspection names are unavailable')
        if isinstance(node, ast.Attribute) and node.attr not in attributes:
            raise ValueError('unsupported cell attribute: '+node.attr)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(x, ast.Attribute) or isinstance(x, ast.Name) and x.id == 'robot'
                   for target in targets for x in ast.walk(target)):
                raise ValueError('robot/API attributes cannot be assigned')
    return tree


def _send(pipe, value):
    pipe.send_bytes(encode(value))


def _receive(pipe):
    return json.loads(pipe.recv_bytes(MAX_WIRE))


class _Robot:
    def __init__(self, pipe):
        self.pipe, self.cell_id, self.serial = pipe, None, 0

    def _call(self, method, params):
        self.serial += 1
        request = dict(protocol=PROTOCOL, kind='rpc', cell_id=self.cell_id,
                       sequence=self.serial, method=method, params=params)
        _send(self.pipe, request)
        reply = _receive(self.pipe)
        if (set(reply) != {'protocol', 'kind', 'cell_id', 'sequence', 'ok', 'value'}
                or reply['protocol'] != PROTOCOL or reply['kind'] != 'reply'
                or reply['cell_id'] != self.cell_id or reply['sequence'] != self.serial
                or type(reply['ok']) is not bool):
            raise RuntimeError('cell reply identity differs')
        if not reply['ok']:
            raise RuntimeError('primitive not completed: '+str(reply['value']))
        return reply['value']

    def public_state(self):
        return self._call('public_state', {})

    def eef_target(self, arm, position, quaternion_wxyz, *, steps=1, gripper='keep', assessment):
        return self._call('eef_target', dict(arm=arm, position=position, quaternion_wxyz=quaternion_wxyz,
                                           steps=steps, gripper=gripper, assessment=assessment))

    def hold(self, *, assessment):
        return self._call('hold', dict(steps=1, assessment=assessment))

    def locate(self, text_prompt, camera='cam_head', min_score=0.2):
        return self._call('locate', dict(text_prompt=text_prompt, camera=camera, min_score=min_score))


class _RescueApi(_Robot):
    """The `api` of `rescue(api)`; the host stamps reasons and assessments and counts each row against the cell."""
    def state(self):
        return self._call('state', {})

    def eef_target(self, arm, pose, gripper='keep'):
        return self._call('eef_target', dict(arm=arm, pose=pose, gripper=gripper))

    def hold(self, n=1):
        return self._call('hold', dict(steps=n))

    def locate(self, text, camera='cam_head', min_score=0.2):
        return self._call('locate', dict(text_prompt=text, camera=camera, min_score=min_score))


class _Output(io.StringIO):
    def write(self, value):
        if self.tell()+len(value) > 4096:
            raise ValueError('cell stdout exceeds limit')
        return super().write(value)


def _limit_from_here(cpu_seconds, memory_bytes):
    import math
    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    mapped = 0
    with contextlib.suppress(OSError, ValueError, IndexError):  # Linux; elsewhere the budget stays absolute
        mapped = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
    for kind, value in ((resource.RLIMIT_CPU, math.ceil(usage.ru_utime + usage.ru_stime) + cpu_seconds),
                        (resource.RLIMIT_AS, mapped + memory_bytes)):
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(kind, (value, value))


def _worker(pipe, workspace, line_budget, cpu_seconds, memory_bytes, methods=METHODS, skills=None):
    if skills is not None and skills.get('profile') == 'general':
        # review.profile general (oeh_policy.general.skills): its own api, and no per-task module in this process.
        from ..general.skills import make_api as SkillRescueApi
    elif skills is not None:
        # review.rescue_skills (oeh_policy.rescue_skills): imported before the limits count and the environment that caps
        # the numeric libraries' threads is cleared.
        from ..rescue_skills import SkillRescueApi
    # No credentials, paths or model clients are passed as worker arguments.
    # Clearing env here does not turn the process into an OS security sandbox.
    os.environ.clear()
    os.chdir(workspace)
    # Hard worker-lifetime CPU and virtual-memory ceilings bound C-heavy
    # builtins/allocation too. They are not model/WAIT/wall deadlines.
    # Both budgets count from here: a spawn child has already re-imported the
    # host's __main__ (a policy server with torch: ~7 CPU-s, GBs mapped), which
    # absolute limits would charge to the cell and kill it with SIGKILL.
    _limit_from_here(cpu_seconds, memory_bytes)
    if skills is None:
        robot = (_RescueApi if 'state' in methods else _Robot)(pipe)
    else:
        robot, methods = SkillRescueApi(pipe, skills), methods | frozenset(skills['source_methods'])
    names = ('abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'len',
             'list', 'max', 'min', 'range', 'round', 'str', 'sum', 'tuple', 'zip',
             'print', 'Exception', 'ValueError', 'RuntimeError',
             # no side effects and nothing past the values given (sweep_blocks round 1: three programs died on isinstance); not hasattr/getattr (a
             # string reaches private names the AST check bans), not type (three arguments make a class)
             'isinstance', 'sorted', 'reversed', 'set')
    import builtins
    namespace = {'__builtins__': {k: getattr(builtins, k) for k in names}, 'robot': robot}
    try:
        while True:
            message = _receive(pipe)
            if message.get('kind') == 'close':
                break
            if (set(message) != {'protocol', 'kind', 'cell_id', 'code'}
                    or message['protocol'] != PROTOCOL or message['kind'] != 'cell'):
                raise RuntimeError('invalid cell message')
            robot.cell_id = message['cell_id']
            output, count = _Output(), [0]
            def trace(frame, event, arg):
                if event == 'line' and frame.f_code.co_filename == '<planner-cell>':
                    count[0] += 1
                    if count[0] > line_budget:
                        raise RuntimeError('cell compute line budget exhausted')
                return trace
            result = dict(protocol=PROTOCOL, kind='result', cell_id=robot.cell_id,
                          status='completed', error_type=None, output='', value=None)
            try:
                tree = validate_source(message['code'], methods)
                namespace.pop('result', None)
                with contextlib.redirect_stdout(output):
                    sys.settrace(trace)
                    try:
                        exec(compile(tree, '<planner-cell>', 'exec'), namespace, namespace)
                    finally:
                        sys.settrace(None)
                result['value'] = namespace.get('result')
                encode(result)  # No opaque handles/functions can leave worker.
            except Exception as exc:
                result.update(status='error', error_type=type(exc).__name__, value=None, error=f'{type(exc).__name__}: {exc}'[:400])
            result['output'] = output.getvalue()
            _send(pipe, result)
    except (EOFError, OSError, BrokenPipeError):
        pass
    finally:
        pipe.close()


class PlannerCells:
    """One persistent worker, explicit cell IDs and a single outstanding RPC."""
    def __init__(self, workspace, *, enabled=False, line_budget=10000,
                 cpu_seconds=2, memory_bytes=256*1024*1024, methods=METHODS, skills=None):
        if enabled is not True:
            raise ValueError('planner Python cells are disabled by default')
        if type(line_budget) is not int or not 100 <= line_budget <= 100000:
            raise ValueError('explicit bounded compute budget required')
        if type(cpu_seconds) is not int or not 1 <= cpu_seconds <= 10:
            raise ValueError('explicit worker lifetime CPU budget required')
        if type(memory_bytes) is not int or not 64*1024*1024 <= memory_bytes <= 1024*1024*1024:
            raise ValueError('explicit worker address-space budget required')
        if methods not in (METHODS, LOCATE_METHODS, RESCUE_METHODS, RESCUE_LOCATE_METHODS):
            raise ValueError('only the cap4, the read-only locate or the review rescue method set exists')
        if skills is not None and methods not in (RESCUE_METHODS, RESCUE_LOCATE_METHODS):
            raise ValueError('skills exist only on the review rescue method set')
        # `methods`: what the worker may ask. `source_methods`: what a cell's source may name; with skills the two differ.
        self.methods = methods if skills is None else methods | frozenset(skills['rpc_methods'])
        self.source_methods = methods if skills is None else methods | frozenset(skills['source_methods'])
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=False)
        context = mp.get_context('spawn')
        self.pipe, child = context.Pipe(duplex=True)
        self.process = context.Process(target=_worker,
            args=(child, str(self.workspace), line_budget, cpu_seconds, memory_bytes,
                  *(() if methods is METHODS else (methods,)), *(() if skills is None else (skills,))), daemon=True)
        self.records, self.active, self.pending = {}, None, None
        self.sequence, self.closed = 0, False
        # The cap is read by the child at its imports; the host's own pools already exist and keep their size.
        restore = ({name: os.environ.get(name) for name in _ONE_THREAD}
                   if methods in (RESCUE_METHODS, RESCUE_LOCATE_METHODS) else {})
        os.environ.update({name: _ONE_THREAD[name] for name in restore})
        try:
            self.process.start()
        except BaseException:
            child.close(); self.pipe.close()
            raise
        finally:
            for name, value in restore.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        child.close()

    def submit(self, cell_id, code):
        validate_source(code, self.source_methods)
        if not isinstance(cell_id, str) or not 1 <= len(cell_id) <= 128:
            raise ValueError('explicit bounded cell identity required')
        sha = hashlib.sha256(code.encode()).hexdigest()
        if cell_id in self.records:
            if self.records[cell_id]['code_sha256'] != sha:
                raise ValueError('cell ID reused with different source')
            return dict(self.records[cell_id])
        if self.closed or self.active is not None:
            raise RuntimeError('cell worker closed or busy')
        self.active = cell_id
        self.records[cell_id] = dict(cell_id=cell_id, code_sha256=sha, status='running', result=None)
        _send(self.pipe, dict(protocol=PROTOCOL, kind='cell', cell_id=cell_id, code=code))
        return dict(self.records[cell_id])

    def poll(self):
        if self.closed:
            raise RuntimeError('cell worker closed; no replay')
        if self.pending is not None:
            if not self.process.is_alive():
                self._unknown('worker_exit_before_rpc_consumed')
                raise WorkerExited('worker exited before its RPC was consumed')
            return dict(self.pending)  # Same unconsumed request, not a new action.
        if not self.pipe.poll(0):
            if not self.process.is_alive():
                self._unknown('worker_exit')
                raise WorkerExited('cell worker exited; host must verify Native boundary; no replay')
            return None
        try:
            value = _receive(self.pipe)
        except (EOFError, OSError) as exc:
            self._unknown('worker_channel_closed')
            raise WorkerExited('cell worker channel closed') from exc
        if value.get('protocol') != PROTOCOL or value.get('cell_id') != self.active:
            self._unknown('worker_identity')
            raise RuntimeError('cell worker identity differs')
        if value.get('kind') == 'rpc':
            if (set(value) != {'protocol','kind','cell_id','sequence','method','params'}
                    or value['sequence'] != self.sequence+1 or value['method'] not in self.methods
                    or not isinstance(value['params'], dict)):
                self._unknown('worker_rpc')
                raise RuntimeError('cell RPC not authorized')
            self.sequence = value['sequence']
            self.pending = value
        elif value.get('kind') == 'result':
            if value.get('status') not in ('completed', 'error'):
                self._unknown('worker_result')
                raise RuntimeError('invalid cell terminal')
            self.records[self.active].update(status=value['status'], result=value)
            self.active = None
        else:
            self._unknown('worker_kind')
            raise RuntimeError('unknown cell response')
        return value

    def reply(self, request, value, *, ok=True):
        if self.closed or self.pending != request:
            raise RuntimeError('stale/unknown cell request; reply is not replay permission')
        try:
            _send(self.pipe, dict(protocol=PROTOCOL, kind='reply', cell_id=request['cell_id'],
                                 sequence=request['sequence'], ok=ok, value=value))
        except (EOFError, OSError) as exc:
            self._unknown('worker_reply_channel_closed')
            raise WorkerExited('worker reply channel closed; not a Native retry') from exc
        self.pending = None

    def _unknown(self, reason):
        if self.active is not None:
            self.records[self.active].update(status='unknown', result={'reason':reason})

    def close(self, reason='owner_closed'):
        if self.closed:
            return
        self.closed = True
        self._unknown(reason)
        self.pipe.close()
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill(); self.process.join(2)
        if self.process.is_alive():
            raise RuntimeError('cell worker closure not established')
