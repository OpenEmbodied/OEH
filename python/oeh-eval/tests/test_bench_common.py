"""The bench.adapter common layer (oeh_eval.bench_common): the old import paths still hand out the same objects, the
entries print what they printed, every adapter's identity hashes the common files it runs, and the README carries the
plugin protocol's contract (G8)."""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from oeh_eval import (bench_common, ebench, ebench_client, libero, libero_official, libero_openwam, robocasa365,
                      robocasa_gr1, robocasa_gr1_client, robocasa_gr1_evidence, robotwin, robotwin_client,
                      robotwin_evidence, robotwin_launch, vlabench, vlabench_client)
from oeh_eval.bench_common import argv, evidence, launch, openwam_server

MOVED = {
    libero_openwam: (openwam_server, ('import_official_server', 'install_report', 'main')),
    robotwin: (openwam_server, ('SERVER_DEFAULTS', 'deploy_device')),
    libero_official: (argv, ('split_argv',)),
    robotwin_launch: (launch, ('HOST', 'STOP_SIGNALS', 'Stopped', '_child_setup', '_lease', '_signal_group', 'free_port',
                               'held_signals', 'probe', 'server_environment', 'spawn', 'stop_all', 'wait_ready')),
    robotwin_evidence: (evidence, ('action_value', 'plain', 'policy_input_digest')),
}


@pytest.mark.parametrize('old', list(MOVED), ids=lambda module: module.__name__)
def test_every_old_import_path_hands_out_the_moved_object_itself(old):
    common, names = MOVED[old]
    for name in names:
        assert getattr(old, name) is getattr(common, name), f'{old.__name__}.{name}'


def test_each_benchmark_keeps_its_own_initial_layout_on_the_common_sidecar():
    assert issubclass(robotwin_evidence.EvidenceLog, evidence.EvidenceLog)
    assert issubclass(robocasa_gr1_evidence.GR1EvidenceLog, evidence.EvidenceLog)
    assert not issubclass(robocasa_gr1_evidence.GR1EvidenceLog, robotwin_evidence.EvidenceLog)
    assert not hasattr(evidence.EvidenceLog, 'initial_layout')
    assert 'initial_layout' in vars(robotwin_evidence.EvidenceLog)
    assert 'initial_layout' in vars(robocasa_gr1_evidence.GR1EvidenceLog)


def test_the_server_entries_print_the_old_help_and_the_lease_its_old_prefix(capsys):
    assert openwam_server.DESCRIPTION == libero_openwam.__doc__  # libero_openwam's docstring is the --help text
    launch._say('no shared OpenWAM session: x')
    assert capsys.readouterr().out == '[oeh_eval.robotwin_launch] no shared OpenWAM session: x\n'


def test_importing_the_common_package_imports_nothing():
    code = ("import sys, oeh_eval.bench_common; "
            "print(sorted(m for m in sys.modules if m.startswith('oeh_eval.') and m != 'oeh_eval.bench_common'))")
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout.strip() == '[]'


EXECUTED = {robotwin: ('argv', 'evidence', 'launch', 'openwam_server'), libero: ('argv', 'openwam_server'),
            ebench: ('argv', 'launch', 'openwam_server'), robocasa365: ('argv', 'launch', 'openwam_server'),
            robocasa_gr1: ('argv', 'evidence', 'launch', 'openwam_server'),
            vlabench: ('argv', 'launch', 'openwam_server')}


def common_imports(package, names):
    """The bench_common modules the listed files import by any statement, a function-level one too (the server entry's
    `main` imports argv when it runs), followed through the bench_common files they reach."""
    todo = [package / f'{name}.py' for name in names if not name.startswith('bench_common/') and name != '__init__']
    seen, found = set(), set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        here = ['oeh_eval', *path.relative_to(package).with_suffix('').parts[:-1]]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                base = (here[:len(here) - node.level + 1] if node.level else []) + (node.module or '').split('.')
                base = [part for part in base if part]
                targets = [base, *(base + [alias.name] for alias in node.names)]
            elif isinstance(node, ast.Import):
                targets = [alias.name.split('.') for alias in node.names]
            else:
                continue
            for parts in targets:
                if parts[:2] == ['oeh_eval', 'bench_common'] and len(parts) > 2 and \
                        (package / 'bench_common' / f'{parts[2]}.py').is_file():
                    found.add(parts[2])
                    todo.append(package / 'bench_common' / f'{parts[2]}.py')
    return found


@pytest.mark.parametrize('adapter', list(EXECUTED), ids=lambda module: module.__name__)
def test_each_adapters_campaign_identity_hashes_the_common_files_it_runs(adapter):
    """What a campaign of this benchmark imports from bench_common is in its EXECUTION_MODULES, and every name there is
    a file (freeze_shared hashes Path(adapter).parent / f"{name}.py"). Two views: what importing the listed modules loads
    (catches a path through a module the list leaves out), and every import statement of the listed files (catches the
    function-level imports a run makes later)."""
    package = Path(adapter.__file__).parent
    listed = {name for name in adapter.EXECUTION_MODULES if name.startswith('bench_common/')}
    assert listed == {'bench_common/__init__', *(f'bench_common/{name}' for name in EXECUTED[adapter])}
    assert all((package / f'{name}.py').is_file() for name in adapter.EXECUTION_MODULES)
    code = ("import importlib, sys; m = importlib.import_module(sys.argv[1]); "
            "[importlib.import_module('oeh_eval.' + n) for n in m.EXECUTION_MODULES if '/' not in n and n != '__init__']; "
            "print(' '.join(sorted(k.rpartition('.')[2] for k in sys.modules if k.startswith('oeh_eval.bench_common.'))))")
    loaded = subprocess.run([sys.executable, '-c', code, adapter.__name__], capture_output=True, text=True,
                            check=True).stdout.split()
    assert set(loaded) <= set(EXECUTED[adapter])
    assert tuple(sorted(set(loaded) | common_imports(package, adapter.EXECUTION_MODULES))) == EXECUTED[adapter]


def test_robotwins_campaign_identity_lists_no_other_benchmarks_module():
    """B2 trimmed RoboTwin's list (bench_common README, Known Limitations): no libero module, and not its compile-time
    bench row either."""
    assert {'libero', 'libero_openwam', 'libero_official', 'robotwin_provider', 'robotwin_emit'}.isdisjoint(
        robotwin.EXECUTION_MODULES)


def test_robocasa365s_campaign_identity_lists_no_other_benchmarks_module():
    """B4 trimmed RoboCasa365's list the same way: the launcher helpers and the server entry it ran through robotwin_launch
    and libero_openwam / libero_official are bench_common's since B1, and its compile-time bench row stays out too."""
    assert {'libero', 'libero_openwam', 'libero_official', 'robotwin', 'robotwin_launch', 'robocasa365_provider',
            'robocasa365_emit'}.isdisjoint(robocasa365.EXECUTION_MODULES)
    assert [name for name in robocasa365.EXECUTION_MODULES if name.startswith(('libero', 'robotwin', 'robocasa_gr1',
                                                                               'vlabench', 'ebench', 'robodojo'))] == []


def test_robocasa_gr1s_campaign_identity_lists_no_other_benchmarks_module_but_the_one_its_review_client_runs():
    """B5 trimmed RoboCasa GR1's lists the same way: the launcher helpers, the server entry and the evidence log it ran
    through robotwin_launch, libero_openwam and robotwin_evidence are bench_common's since B1, and its compile-time bench
    row stays out too. libero_official stays, in both lists, for as long as the review condition's client
    (oeh_policy.robocasa_gr1_runner) imports split_argv through it (test_bench_plugins.CROSS_FAMILY_ALLOWED)."""
    from oeh_policy import robocasa_gr1_runner
    assert {'libero', 'libero_openwam', 'robotwin', 'robotwin_launch', 'robotwin_evidence', 'robocasa_gr1_provider',
            'robocasa_gr1_matrix'}.isdisjoint(robocasa_gr1.EXECUTION_MODULES)
    others = ('libero', 'robotwin', 'robocasa365', 'vlabench', 'ebench', 'robodojo')
    assert [name for name in robocasa_gr1.EXECUTION_MODULES if name.startswith(others)] == ['libero_official']
    assert [name for name in robocasa_gr1_client.EVALUATOR_MODULES if name.startswith(others)] == ['libero_official.py']
    assert 'from oeh_eval.libero_official import split_argv' in Path(robocasa_gr1_runner.__file__).read_text(
        encoding='utf-8')
    # Every evaluator file is one the campaign freeze hashed (freeze_shared reads its digest from files_sha256).
    assert {name.removesuffix('.py') for name in robocasa_gr1_client.EVALUATOR_MODULES} <= \
        set(robocasa_gr1.EXECUTION_MODULES)


def test_vlabenchs_campaign_identity_lists_no_other_benchmarks_module():
    """B6 trimmed VLABench's list the same way: the launcher helpers and the server entry it ran through robotwin_launch
    and libero_openwam / libero_official are bench_common's since B1, and its compile-time bench row stays out too. Its
    review condition's client (oeh_policy.vlabench_runner) imports only vlabench_client and runtime_config from oeh_eval,
    so no other benchmark's module is left to hash; its client's EVALUATOR_MODULES never listed one."""
    from oeh_policy import vlabench_runner
    assert {'libero', 'libero_openwam', 'libero_official', 'robotwin', 'robotwin_launch', 'robotwin_evidence',
            'vlabench_provider', 'vlabench_emit'}.isdisjoint(vlabench.EXECUTION_MODULES)
    others = ('libero', 'robotwin', 'robocasa365', 'robocasa_gr1', 'ebench', 'robodojo')
    assert [name for name in vlabench.EXECUTION_MODULES if name.startswith(others)] == []
    assert [name for name in vlabench_client.EVALUATOR_MODULES if name.startswith(others)] == []
    runner = Path(vlabench_runner.__file__).read_text(encoding='utf-8')
    assert 'from oeh_eval import runtime_config, vlabench_client' in runner and 'libero_official' not in runner
    # Every evaluator file is one the campaign freeze hashed (freeze_shared reads its digest from files_sha256).
    assert {name.removesuffix('.py') for name in vlabench_client.EVALUATOR_MODULES} <= set(vlabench.EXECUTION_MODULES)


def test_ebenchs_campaign_identity_lists_no_other_benchmarks_module():
    """B7 trimmed EBench's list the same way: the launcher helpers and the server entry it ran through robotwin_launch and
    libero_openwam / libero_official are bench_common's since B1, and its compile-time bench row stays out too. Its review
    condition's client (oeh_policy.ebench_runner) imports only ebench_client and runtime_config from oeh_eval, so no
    other benchmark's module is left to hash; its client's EVALUATOR_MODULES never listed one."""
    from oeh_policy import ebench_runner
    assert {'libero', 'libero_openwam', 'libero_official', 'robotwin', 'robotwin_launch', 'robotwin_evidence',
            'ebench_provider', 'ebench_emit'}.isdisjoint(ebench.EXECUTION_MODULES)
    others = ('libero', 'robotwin', 'robocasa365', 'robocasa_gr1', 'vlabench', 'robodojo')
    assert [name for name in ebench.EXECUTION_MODULES if name.startswith(others)] == []
    assert [name for name in ebench_client.EVALUATOR_MODULES if name.startswith(others)] == []
    runner = Path(ebench_runner.__file__).read_text(encoding='utf-8')
    assert 'from oeh_eval import ebench_client, runtime_config' in runner and 'libero_official' not in runner
    # Every evaluator file is one the campaign freeze hashed (freeze_shared reads its digest from files_sha256).
    assert {name.removesuffix('.py') for name in ebench_client.EVALUATOR_MODULES} <= set(ebench.EXECUTION_MODULES)


def test_robodojos_campaign_identity_lists_no_other_benchmarks_module():
    """B8 looked at RoboDojo's list, the last: it never listed another benchmark's module (RoboDojo ran none of the old
    launcher helpers), so nothing is trimmed and its identity is unchanged. Its bench row stays out (robodojo_provider,
    robodojo_emit and robodojo_summary run at compile and report time, as the compiler and the CLI do), and every
    oeh_eval module the policy side imports outside another benchmark's own modules (oeh_policy.deploy, model, runtime
    and cli, which a RoboDojo attempt runs) is one the campaign freeze hashes."""
    import oeh_policy
    from oeh_eval import robodojo
    assert {'robodojo_provider', 'robodojo_emit', 'robodojo_summary', 'matrix', 'matrix_emit', 'plugins', 'registry',
            'cli'}.isdisjoint(robodojo.EXECUTION_MODULES)
    others = ('libero', 'robotwin', 'robocasa365', 'robocasa_gr1', 'vlabench', 'ebench')
    assert [name for name in robodojo.EXECUTION_MODULES if name.startswith(others)] == []
    imported = {}
    for path in sorted(Path(oeh_policy.__file__).parent.glob('*.py')):
        if path.stem.startswith(others):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.module == 'oeh_eval':
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and (node.module or '').startswith('oeh_eval.'):
                names = [node.module.split('.')[1]]
            elif isinstance(node, ast.Import):
                names = [alias.name.split('.')[1] for alias in node.names if alias.name.startswith('oeh_eval.')]
            else:
                continue
            for name in names:
                imported.setdefault(name, set()).add(path.stem)
    assert imported == {'direct_bridge': {'deploy'}, 'runtime_config': {'deploy', 'model', 'runtime'},
                        'install': {'cli'}}
    assert set(imported) <= set(robodojo.EXECUTION_MODULES)


def test_the_clients_evaluator_identity_covers_the_common_files_they_import():
    assert 'bench_common/evidence.py' in robotwin_client.EVALUATOR_MODULES
    assert {'bench_common/evidence.py', 'bench_common/argv.py'} <= set(robocasa_gr1_client.EVALUATOR_MODULES)


SECTIONS = ('Purpose', 'Configuration', 'Extension points', 'Model Experience', 'Known Limitations and Deferred Work')


def test_the_readme_carries_the_plugin_contract():
    """G8 (plugin protocol R10.1/R10.2): the five sections, and Model Experience as H3 with the three H4s."""
    text = (Path(bench_common.__file__).parent / 'README.md').read_text(encoding='utf-8')
    assert re.findall(r'(?m)^## (.+)$', text) == list(SECTIONS)
    experience = text.split('## Model Experience', 1)[1].split('\n## ', 1)[0]
    assert re.findall(r'(?m)^### ', experience)
    assert re.findall(r'(?m)^#### (.+)$', experience) == ['What the model sees', 'Token effect', 'Cache effect']
    assert 'None, as ' in experience
