"""Import identity and ownership regressions after the C2 directory move."""
import importlib
from pathlib import Path
import subprocess
import sys

import pytest

OWNED = 'stmem stmem_frames stmem_queries stmem_updates stmem_events stmem_tracking stmem_lifecycle stmem_anchors stmem_completeness stmem_images stmem_llm_contract semmem_context semmem_lifecycle task_tree task_tree_runtime event_tree_time memory_time memory_migration memory_prompt memory_context'.split()


@pytest.mark.parametrize('name',OWNED)
def test_old_import_is_same_implementation_module(name):
    old=importlib.import_module('oeh_policy.'+name)
    new=importlib.import_module('oeh_policy.memory.'+name)
    assert old is new
    assert Path(new.__file__).parent.name == ('context' if name in {'stmem_events', 'memory_context', 'semmem_context'} else 'memory')
    old._compatibility_probe=object()
    assert new._compatibility_probe is old._compatibility_probe
    del old._compatibility_probe


@pytest.mark.parametrize('first',['oeh_policy.runtime','oeh_policy.stmem_perception','oeh_policy.memory.task_tree','oeh_policy.memory.stmem'])
def test_fresh_import_order_has_no_cycle(first):
    subprocess.run([sys.executable,'-c',f'import importlib; importlib.import_module({first!r}); import oeh_policy.memory.memory_prompt; import oeh_policy.context_controller'],check=True,capture_output=True,text=True)


def test_canonical_contract_remains_packaged_once_and_memory_owned_description_uses_it():
    from oeh_policy.memory.memory_prompt import fixed_description
    from importlib.resources import files
    root=files('oeh_policy')
    assert root.joinpath('llm_interaction_contract.md').is_file()
    assert not root.joinpath('memory','llm_interaction_contract.md').is_file()
    text=fixed_description('hierarchical-policy')
    # 48da61c59 reworded the time base to "episode simulation seconds".
    assert 'simulation seconds' in text and 'start_time_s' not in text
    from oeh_policy.context.action_contract import policy_prompt
    assert 'start_time_s' in policy_prompt('hierarchical-policy')
    assert all(part in policy_prompt('hierarchical-policy') for part in text.split('\n\n'))
    assert 'start_step' not in text
