"""Module/round attribution of additions; estimates are not provider billing."""
import json
import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path


def local_text_tokens(value):
    """Diagnostics must not trigger an unbounded tokenizer download in the task loop."""
    from tiktoken.registry import ENCODINGS
    if 'o200k_base' not in ENCODINGS:
        url = 'https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken'
        directory = os.environ.get('TIKTOKEN_CACHE_DIR', os.environ.get('DATA_GYM_CACHE_DIR',
                                    str(Path(tempfile.gettempdir()) / 'data-gym-cache')))
        path = Path(directory) / hashlib.sha1(url.encode()).hexdigest()
        expected = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'
        if not directory or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('local o200k_base tokenizer cache unavailable')
    from .input_context import text_tokens
    return text_tokens(value)


class TokenAttribution:
    def __init__(self, runtime, images):
        self.runtime, self.images = runtime, images
        self.total = defaultdict(int)
        self.pending = defaultdict(int)
        self.unknown = set()
        self.initialized = False
        self.retention = 'provider_managed'
        self.errors = []

    def add(self, module, value):
        try:
            count = local_text_tokens(value)
        except Exception as exc:
            self.unknown.add(module)
            error = {'module': module, 'error_type': type(exc).__name__}
            if error not in self.errors:
                self.errors.append(error)
            return
        self.pending[module] += count

    def packet(self, text, images):
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            self.add('context_controller', text)
        else:
            if 'state_context' in value:
                state = dict(value['state_context'])
                framework = dict(state.get('framework_context', {}))
                proposal = framework.pop('student_proposal', None)
                state['framework_context'] = framework
                if proposal is not None:
                    self.add('wam', proposal)
                self.add('state_registry', state)
                for key, item in value.items():
                    if key != 'state_context':
                        self.add('semmem' if key == 'semantic_context' else 'context_controller', {key: item})
            else:
                module = 'observation'
                if 'stmem_notification' in value or 'memory_update_response' in value:
                    module = 'stmem'
                elif 'semmem_update_response' in value:
                    module = 'semmem'
                elif 'memory_query_response' in value:
                    result = value['memory_query_response'].get('result', {})
                    module = 'semmem' if any(k in result for k in ('TaskTree', 'TaskQueues', 'EventQueue', 'nodes')) else 'stmem'
                self.add(module, value)
        image_count = self.images.token_estimate(images)
        if image_count is None:
            self.unknown.add('vision')
        else:
            self.pending['vision'] += image_count

    def emit(self, kind, record):
        try:
            directory = self.runtime.output / 'context'
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / 'token-attribution.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'event': kind, **record}, separators=(',', ':')) + '\n')
            self.runtime.emit(kind, record)
        except OSError as exc:
            self.errors.append({'operation': kind, 'error_type': type(exc).__name__})
            try:
                self.runtime.emit('context_record_error', self.errors[-1])
            except OSError:
                pass  # The error remains available on the controller.

    def before_call(self, brain, packet):
        if not self.initialized:
            self.add('module_desc', brain.prompt)
            self.add('tool_schema', brain.tool)
            self.initialized = True
        rows = {}
        for module in sorted(set(self.total) | set(self.pending) | self.unknown):
            previous, new = self.total[module], self.pending[module]
            rows[module] = {'previous_accumulated_tokens_estimate': previous,
                            'new_tokens_estimate': new,
                            'accumulated_tokens_estimate': previous + new,
                            'complete_estimate': module not in self.unknown}
            if module in self.unknown:
                rows[module].update(previous_accumulated_tokens_estimate=None,
                                    new_tokens_estimate=None, accumulated_tokens_estimate=None,
                                    known_tokens_lower_bound=previous + new)
            self.total[module] += new
        self.pending.clear()
        self.emit('context_module_tokens', {'decision': packet.get('decision'), 'model_call': brain.calls,
            'request_id': packet.get('request_id'), 'modules': rows, 'retention': self.retention,
            'method': 'o200k_base fragment counts + image patch proxy; historical additions, not exact retained input or billing',
            'estimation_errors': list(self.errors)})

    def model_result(self, brain, data, packet):
        # Actual usage remains attributed to the model caller, never apportioned
        # to input modules as if provider billing exposed that decomposition.
        self.record_module_call('task_llm', brain.calls, data.get('usage') or {}, decision=packet.get('decision'))
        output = [{k: v for k, v in item.items() if k not in {'encrypted_content', 'signature'}}
                  for item in data.get('output', [])]
        self.add('task_llm', output)
        codex = data.get('codex') or {}
        if any(item.get('event') == 'thread/compacted' or item.get('item') == 'contextCompaction'
               for item in codex.get('native_items', []) if isinstance(item, dict)):
            self.retention = 'provider_compacted_size_unknown'

    def record_module_call(self, module, call_index, usage, *, decision=None):
        self.emit('module_model_usage', {'owner_module': module, 'model_call': call_index,
                                        'decision': decision, 'usage': usage, 'source': 'provider_reported'})
