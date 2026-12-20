"""Equivalent perception/context relocation: module identity and old CLI entrypoints."""
import importlib
from pathlib import Path
import subprocess
import sys

import pytest

LAYERS={
    'perception':'stmem_perception stmem_inference stmem_geometry stmem_crossview stmem_calibration'.split(),
    # stmem_confirmation and stmem_semantics are memory's since F7b (three paths, one module: tests/test_memory_stmem_helpers.py)
    'context':'context_controller context_views state_context input_context stmem_events memory_context semmem_context'.split(),
}


@pytest.mark.parametrize('layer,name',[(layer,name) for layer,names in LAYERS.items() for name in names])
def test_old_and_canonical_modules_share_one_implementation(layer,name):
    old=importlib.import_module('oeh_policy.'+name)
    canonical=importlib.import_module('oeh_policy.'+layer+'.'+name)
    assert old is canonical and Path(canonical.__file__).parent.name==layer
    old._test_identity=object()
    assert canonical._test_identity is old._test_identity
    del old._test_identity


@pytest.mark.parametrize('module',['oeh_policy.stmem_perception','oeh_policy.perception.stmem_perception',
                                  'oeh_policy.stmem_inference','oeh_policy.perception.stmem_inference'])
def test_old_and_new_worker_cli_help_without_model_or_simulator(module):
    result=subprocess.run([sys.executable,'-m',module,'--help'],capture_output=True,text=True,check=True)
    assert '--config' in result.stdout


@pytest.mark.parametrize('first',['oeh_policy.context.context_controller','oeh_policy.perception.stmem_perception','oeh_policy.memory.stmem'])
def test_three_layers_import_in_fresh_process(first):
    subprocess.run([sys.executable,'-c',f'import importlib; importlib.import_module({first!r}); import oeh_policy.runtime; import oeh_policy.teacher; import oeh_policy.context.input_context; import oeh_policy.perception.stmem_inference'],capture_output=True,text=True,check=True)
