"""Resource truth, deterministic queues, review binding, local media and HTTP boundaries."""
import copy
import hashlib
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from oeh_eval.experiment_console.collector import Collector, html_document, media_binding
from oeh_eval.experiment_console.planner import annotate_cards, make_plan, PlanError
from oeh_eval.experiment_console.server import Application, Handler
from oeh_eval.experiment_console.telemetry import journal_usage
from oeh_eval.experiment_console.remote_campaign import read_campaign


BASELINE = {'runtime_source_pin': 'a' * 40, 'branch': 'research/precision-perception'}
CATALOG = {'native_source_pin': 'b' * 40, 'categories': [{'id': 'precision', 'name': 'precision', 'count': 4}],
           'tasks': [{'id': name, 'category': 'precision', 'max_step': cap, 'source_sha256': 'c' * 64}
                     for name, cap in [('large', 1900), ('medium', 1050), ('small', 300), ('tiny', 300)]]}


def card(index, occupants=None, used=4):
    return {'index': index, 'uuid': f'GPU-{index}', 'name': 'NVIDIA GeForce RTX 5090', 'used_mib': used,
            'total_mib': 32607, 'temperature_c': 30, 'utilization': 0,
            'occupants': occupants or [{'kind': 'idle', 'label': '空闲', 'memory_mib': 4}]}


def snapshot():
    config = {'simulation_gpus': {'1': 2, '3': 2}, 'native_reserve_mib': 12250}
    tasks = [{'task': 'old', 'gpu': 1, 'status': 'running', 'steps': 100, 'cap': 400}]
    cards = [card(1, [{'kind': 'simulation', 'label': 'old', 'task': 'old', 'pid': 123, 'memory_mib': 8250}], 8250),
             card(3), card(7, [{'kind': 'wam', 'label': 'OpenWAM', 'pid': 10, 'memory_mib': 25000}], 25000)]
    return {'gpu_captured_utc': datetime.now(timezone.utc).isoformat(), 'captured_utc': datetime.now(timezone.utc).isoformat(),
            'gpus': annotate_cards(cards, tasks, config), 'tasks': [], 'experiments': [], 'errors': [], 'revision': 'r'}


def request():
    return {'name': 'Precision comparison', 'tasks': ['tiny', 'large', 'small', 'medium'], 'gpus': [1, 3], 'wam_gpu': 7,
            'seed': 0, 'layout': 0}


def test_native_catalog_is_complete_and_caps_have_source_provenance():
    repo = Path(__file__).resolve().parents[3]
    catalog = json.loads((repo / 'experiments/console/task-catalog.json').read_text())
    assert len(catalog['tasks']) == len({t['id'] for t in catalog['tasks']}) == 42
    assert len(catalog['categories']) == 5
    assert sum(c['count'] for c in catalog['categories']) == 42
    assert all(t['max_step'] > 0 and len(t['source_sha256']) == 64 for t in catalog['tasks'])
    caps = {t['id']: t['max_step'] for t in catalog['tasks']}
    assert caps['fasten_screws'] == 1900 and caps['deposit_coin'] == 300


def test_zero_utilization_does_not_make_foreign_or_model_card_free():
    cards = [card(0, [{'kind': 'foreign', 'label': '其他任务', 'pid': 4, 'memory_mib': 1}], 1),
             card(7, [{'kind': 'wam', 'label': 'OpenWAM', 'pid': 2, 'memory_mib': 10}], 10)]
    values = annotate_cards(cards, [], {'simulation_gpus': {'0': 2, '7': 2}})
    assert all(not c['selectable'] and c['free_slots_now'] == 0 for c in values)


def test_resident_perception_and_native_growth_limit_current_and_future_slots():
    roles = [{'kind': 'perception', 'memory_mib': 8500, 'pid': 1},
             {'kind': 'simulation', 'memory_mib': 8250, 'pid': 2}]
    tasks = [{'task': 'old', 'gpu': 1, 'status': 'running', 'cap': 600, 'steps': 100}]
    value = annotate_cards([card(1, roles, 16750)], tasks, {'simulation_gpus': {'1': 2}})[0]
    assert value['queue_slots'] == 1 and value['free_slots_now'] == 0 and value['selectable']
    assert len(value['occupants']) == 2
    assert roles[0]['kind'] == 'perception'  # probe/source data are not relabelled idle


def test_plan_is_deterministic_each_case_once_and_preserves_native_caps():
    state = snapshot()
    plan = make_plan(state, request(), CATALOG, BASELINE)
    other = make_plan(state, {**request(), 'tasks': list(reversed(request()['tasks'])), 'gpus': [3, 1]}, CATALOG, BASELINE)
    assert plan['fingerprint'] == other['fingerprint']
    assert len(plan['tasks']) == 4 and {t['task'] for t in plan['tasks']} == set(request()['tasks'])
    assert [t['max_step'] for t in plan['tasks']] == [1900, 1050, 300, 300]
    assert plan['total_steps'] == 3550 and plan['reuse_wam']
    assert plan['remote_jobs_started'] == 0 and plan['requires_preflight']
    assert next(l for l in plan['lanes'] if l['gpu'] == 1 and l['slot'] == 0)['waiting_for'] == 'old'


@pytest.mark.parametrize('change', [
    {'tasks': ['large', 'large']}, {'tasks': ['unknown']}, {'tasks': []}, {'gpus': [7]},
    {'gpus': [1, 1]}, {'gpus': [True]}, {'wam_gpu': 1}, {'seed': -1}, {'layout': '0'}, {'name': ''},
    {'shell': 'anything'},
])
def test_plan_rejects_invalid_selection_and_role_conflicts(change):
    with pytest.raises(PlanError):
        make_plan(snapshot(), {**request(), **change}, CATALOG, BASELINE)


@pytest.mark.parametrize('change', [
    {'gpu_captured_utc': (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()},
    {'gpu_captured_utc': (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()},
    {'resource_error': 'SSH authentication failed'}, {'errors': ['campaign unavailable']},
])
def test_stale_or_partial_failed_collection_cannot_create_plan(change):
    with pytest.raises(PlanError):
        make_plan({**snapshot(), **change}, request(), CATALOG, BASELINE)


def test_new_wam_deployment_uses_model_footprint_not_native_footprint():
    state = snapshot()
    state['gpus'][-1] = {**card(7, used=10000), 'selectable': False}
    with pytest.raises(PlanError, match='显存不足'):
        make_plan(state, request(), CATALOG, BASELINE)


def fake_collector(tmp_path):
    state = snapshot()
    media = tmp_path / 'media';media.mkdir()
    config = {'local_root': str(tmp_path / 'local'), 'media_root': str(media), 'baseline': BASELINE}
    return SimpleNamespace(config=config, catalog=CATALOG, get=lambda: copy.deepcopy(state), refresh=lambda: True, refresh_local=lambda: True,
                           state=state)


def test_confirm_creates_only_reviewed_queue_once_and_records_identity(tmp_path):
    collector = fake_collector(tmp_path)
    app = Application(collector)
    plan = app.preview(request())
    created = app.create(plan['plan_id'])
    manifest = json.loads(Path(created['manifest']).read_text())
    assert manifest['status'] == 'prepared' and manifest['remote_jobs_started'] == 0
    assert manifest['selected_gpu_uuids'] == {'1': 'GPU-1', '3': 'GPU-3', '7': 'GPU-7'}
    assert Path(created['manifest']).with_name('queue.csv').is_file()
    with pytest.raises(PlanError, match='过期'):
        app.create(plan['plan_id'])


def test_foreign_occupant_between_preview_and_confirmation_blocks_creation(tmp_path):
    collector = fake_collector(tmp_path)
    app = Application(collector)
    preview = app.preview(request())
    collector.state['gpus'][0]['selectable'] = False
    with pytest.raises(PlanError):
        app.create(preview['plan_id'])
    assert not list((tmp_path / 'local').glob('experiments/*/manifest.json'))


def test_changed_running_queue_requires_new_review(tmp_path):
    collector = fake_collector(tmp_path)
    app = Application(collector)
    preview = app.preview(request())
    collector.state['gpus'][0]['running_tasks'][0]['steps'] += 10
    with pytest.raises(PlanError, match='队列已改变'):
        app.create(preview['plan_id'])


def test_failed_queue_write_leaves_no_visible_partial_experiment_and_can_retry(tmp_path, monkeypatch):
    from oeh_eval.experiment_console import server as module
    collector = fake_collector(tmp_path);app = Application(collector);preview = app.preview(request())
    original = module.csv.DictWriter.writerows
    def fail(*args): raise OSError('disk full')
    monkeypatch.setattr(module.csv.DictWriter, 'writerows', fail)
    with pytest.raises(OSError):
        app.create(preview['plan_id'])
    assert not list((tmp_path / 'local/experiments').glob('*/manifest.json'))
    assert not list((tmp_path / 'local/.pending').glob('*'))
    monkeypatch.setattr(module.csv.DictWriter, 'writerows', original)
    assert app.create(preview['plan_id'])['status'] == 'prepared'


def test_media_uses_exact_experiment_namespace_and_labels_partial(tmp_path):
    video = tmp_path / 'coin/current/attempt-1/batch/case/videos/head-left_wrist-right_wrist-scene-frames-partial.mp4'
    video.parent.mkdir(parents=True);video.write_bytes(b'video')
    campaign = {'id': 'current'}
    value = media_binding(tmp_path, campaign, 'coin', 'aborted')
    assert value['partial'] and value['path'] == str(video)
    assert media_binding(tmp_path, {'id': 'other'}, 'coin', 'failure') is None
    assert media_binding(tmp_path, campaign, 'coin', 'running') is None


def test_media_symlink_escape_is_never_published(tmp_path):
    root = tmp_path / 'media';root.mkdir()
    outside = tmp_path / 'outside.mp4';outside.write_bytes(b'private')
    link = root / 'task/campaign/videos/head-left_wrist-right_wrist.mp4'
    link.parent.mkdir(parents=True);link.symlink_to(outside)
    assert media_binding(root, {'id': 'campaign'}, 'task', 'failure') is None


def test_multiple_attempts_do_not_silently_link_the_old_video(tmp_path):
    for attempt in ['attempt-1', 'attempt-2']:
        video = tmp_path / 'task/campaign' / attempt / 'batch/task__standard__g0__l0/videos/head-left_wrist-right_wrist.mp4'
        video.parent.mkdir(parents=True);video.write_bytes(attempt.encode())
    assert media_binding(tmp_path, {'id': 'campaign'}, 'task', 'failure') is None


def test_generated_html_is_self_contained_and_json_cannot_break_script():
    state = snapshot();state['server_name'] = '</script><img src=x onerror=alert(1)>'
    document = html_document(state, CATALOG, BASELINE)
    assert '</script><img' not in document
    assert '\\u003c/script>' in document
    assert '/*__STYLE__*/' not in document and '/*__APP__*/' not in document
    assert 'repeat(6,minmax(0,1fr))' in document
    assert 'https://fonts.' not in document


@pytest.fixture
def http_console(tmp_path):
    collector = fake_collector(tmp_path)
    file = Path(collector.config['media_root']) / 'video.mp4';file.write_bytes(b'0123456789')
    collector.state['tasks'] = [{'task': 'small', 'experiment_id': 'round', 'status': 'failure',
                                'media': {'path': str(file), 'url': '/media/round/small', 'partial': False}}]
    collector.state['experiments'] = [{'id': 'round', 'name': 'Round'}]
    app = Application(collector)
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler);httpd.app = app
    thread = threading.Thread(target=httpd.serve_forever, daemon=True);thread.start()
    base = f'http://127.0.0.1:{httpd.server_port}'
    yield base, app
    httpd.shutdown();httpd.server_close();thread.join()


def post(base, app, path, value, **headers):
    values = {'Content-Type': 'application/json', 'Origin': base, 'X-OEH-Token': app.token, **headers}
    return urlopen(Request(base + path, data=json.dumps(value).encode(), headers=values), timeout=3)


def test_http_range_seek_and_head_are_supported(http_console):
    base, app = http_console
    with urlopen(Request(base + '/media/round/small', headers={'Range': 'bytes=2-5'})) as response:
        assert response.status == 206 and response.read() == b'2345'
        assert response.headers['Content-Range'] == 'bytes 2-5/10'
    with urlopen(Request(base + '/media/round/small', method='HEAD')) as response:
        assert response.headers['Content-Length'] == '10' and response.read() == b''
    with pytest.raises(HTTPError) as exc:
        urlopen(Request(base + '/media/round/small', headers={'Range': 'bytes=30-40'}))
    assert exc.value.code == 416


def test_http_review_create_requires_origin_token_and_prior_preview(http_console):
    base, app = http_console
    for headers in [{'Origin': 'https://other.example'}, {'X-Oeh-Token': 'bad'}]:
        with pytest.raises(HTTPError) as exc:
            post(base, app, '/api/plan', request(), **headers)
        assert exc.value.code == 403
    with pytest.raises(HTTPError) as exc:
        post(base, app, '/api/experiments', {'plan_id': 'not-reviewed'})
    assert exc.value.code == 409
    with post(base, app, '/api/plan', request()) as response:
        plan = json.load(response)
    with post(base, app, '/api/experiments', {'plan_id': plan['plan_id']}) as response:
        assert response.status == 201 and json.load(response)['remote_jobs_started'] == 0


def test_http_export_omits_write_token_and_unknown_media_is_not_a_file_api(http_console):
    base, app = http_console
    with urlopen(base + '/') as response:
        assert app.token in response.read().decode()
    with urlopen(base + '/export/round.html') as response:
        document = response.read().decode()
        assert app.token not in document and '"csrf": ""' in document
        assert '"selected_experiment": "round"' in document
    for path in ['/media/round/../../../private', '/media/round/unknown']:
        with pytest.raises(HTTPError) as exc:
            urlopen(base + path)
        assert exc.value.code == 404


def test_collection_failure_keeps_prior_evidence_and_disables_planning(tmp_path, monkeypatch):
    from oeh_eval.experiment_console import collector as module
    catalog = tmp_path / 'catalog.json';catalog.write_text(json.dumps(CATALOG))
    cfg = {'catalog': str(catalog), 'local_root': str(tmp_path / 'local'), 'media_root': str(tmp_path / 'media'),
           'server_name': 'test', 'campaigns': [{'id': 'round', 'name': 'Round'}], 'baseline': BASELINE,
           'simulation_gpus': {'1': 2}}
    instance = Collector(cfg)
    instance.snapshot = {**snapshot(), 'tasks': [{'task': 'small', 'status': 'running', 'experiment_id': 'round',
                                               'gpu': 1, 'cap': 300, 'steps': 10, 'total_tokens': 12345}],
                         'experiments': [{'id': 'round', 'captured_utc': '2026-10-28T04:00:00+00:00'}]}
    def failure(*args): raise RuntimeError('unavailable')
    monkeypatch.setattr(module, 'collect_gpu', failure);monkeypatch.setattr(module, 'collect_campaign', failure)
    instance.refresh()
    value = instance.get()
    assert value['tasks'][0]['total_tokens'] == 12345 and value['resource_error']
    assert all(not c['selectable'] for c in value['gpus'])
    assert (tmp_path / 'local/pages/round/index.html').exists()


def journal_fixture(root):
    index = root / 'context/interactions/index.jsonl';index.parent.mkdir(parents=True)
    usage = {'input_tokens': 1000, 'output_tokens': 50, 'input_tokens_details': {'cached_tokens': 800}}
    provider = root / 'teacher/call-output.json';provider.parent.mkdir();provider.write_text(json.dumps({'request_id': 'wire-1', 'usage': usage}))
    rows = []
    def add(kind, payload, refs=None):
        sequence = len(rows);path = index.parent / (str(sequence) + '.json');path.write_text(json.dumps(payload))
        rows.append({'kind': kind, 'sequence': sequence, 'epoch': 0, 'request_id': 'packet', 'payload_ref': path.name,
                     'payload_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'source_refs': refs or []})
    add('model_submitted', {'submission_id': 'wire-1'})
    add('model_output', {'submission': {'submission_id': 'wire-1', 'sequence': 0}, 'usage': usage},
        [{'path': 'teacher/call-output.json', 'sha256': hashlib.sha256(provider.read_bytes()).hexdigest()}])
    add('seed_submitted', {'submission_id': 'wire-2'})
    add('reset_confirmed', {})
    index.write_bytes(('\n'.join(map(json.dumps, rows)) + '\n').encode() + b'{"kind":')
    return root, provider


def test_hash_verified_usage_ignores_incomplete_tail_and_keeps_unknown_submission(tmp_path):
    root, _ = journal_fixture(tmp_path)
    value = journal_usage(root)
    assert value['total_tokens'] == 1050  # cached800 is a subset, not another800 billed inputs
    assert value['cached_input_tokens'] == 800
    assert value['submitted_calls'] == 2 and value['output_calls'] == 1
    assert value['submissions_without_output'] == 1 and not value['usage_complete_at_cutoff']
    assert value['confirmed_resets'] == 1


def test_provider_hash_tampering_is_reported_instead_of_publishing_false_usage(tmp_path):
    root, provider = journal_fixture(tmp_path)
    provider.write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        journal_usage(root)


def test_generic_reader_preserves_abort_and_unknown_usage_without_runtime(tmp_path):
    task_root = tmp_path / 'results/small';task_root.mkdir(parents=True)
    (tmp_path / 'launch-definition.json').write_text(json.dumps({'tasks': [{'task': 'small', 'lock_root': str(task_root),
        'native_cap': 300, 'simulation_lane': 3, 'case_id': 'small__standard__g0__l0'}]}))
    (tmp_path / 'queue-status.json').write_text(json.dumps({'tasks': {'small': {'status': 'running', 'slot': 1}}}))
    result_path = task_root / 'batch/small__standard__g0__l0/result.json';result_path.parent.mkdir(parents=True)
    result_path.write_text(json.dumps({'outcome': {'status': 'aborted', 'native': {'valid': False}, 'reason': 'provider overloaded'},
                                     'execution': {'total_receipts': 258}}))
    value = read_campaign(tmp_path)['tasks'][0]
    assert value['status'] == 'aborted' and value['score'] is None and value['steps'] == 258
    assert 'total_tokens' not in value and value['group'] == 3


def test_cli_registers_new_round_without_starting_any_job(tmp_path, monkeypatch):
    from oeh_eval.experiment_console.__main__ import main
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'campaigns': [], 'owned_roots': ['/root/xy']}))
    monkeypatch.setattr('sys.argv', ['oeh-experiments', '--config', str(config), '--register-root', '/root/xy/new-round',
                                   '--id', 'new-round', '--name', 'New round'])
    main()
    value = json.loads(config.read_text())
    assert value['campaigns'] == [{'id': 'new-round', 'name': 'New round', 'remote_root': '/root/xy/new-round',
                                   'media_namespace': 'new-round'}]


def test_registration_cannot_escape_the_owned_group_root(tmp_path, monkeypatch):
    from oeh_eval.experiment_console.__main__ import main
    config = tmp_path / 'config.json';config.write_text(json.dumps({'campaigns': [], 'owned_roots': ['/root/xy']}))
    monkeypatch.setattr('sys.argv', ['oeh-experiments', '--config', str(config), '--register-root', '/root/xy/../other',
                                   '--id', 'new-round', '--name', 'New round'])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and json.loads(config.read_text())['campaigns'] == []


def test_registering_a_prepared_experiment_transitions_to_observed_without_duplicates(tmp_path, monkeypatch):
    from oeh_eval.experiment_console import collector as module
    catalog = tmp_path / 'catalog.json';catalog.write_text(json.dumps(CATALOG))
    root = tmp_path / 'local';draft = root / 'experiments/round/manifest.json';draft.parent.mkdir(parents=True)
    draft.write_text(json.dumps({'name': 'Round', 'tasks': [{'task': 'small'}]}))
    cfg = {'catalog': str(catalog), 'local_root': str(root), 'media_root': str(tmp_path / 'media'),
           'server_name': 'test', 'campaigns': [{'id': 'round', 'name': 'Round'}], 'baseline': BASELINE,
           'simulation_gpus': {'3': 2}}
    monkeypatch.setattr(module, 'collect_gpu', lambda *args: {'captured_utc': datetime.now(timezone.utc).isoformat(), 'gpus': [card(3)]})
    monkeypatch.setattr(module, 'collect_campaign', lambda *args: {'captured_utc': datetime.now(timezone.utc).isoformat(),
        'tasks': [{'task': 'small', 'status': 'running', 'group': 3, 'cap': 300, 'steps': 1}]})
    instance = Collector(cfg);instance.refresh();value = instance.get()
    assert len(value['experiments']) == len(value['tasks']) == 1
    assert value['tasks'][0]['status'] == 'running' and value['experiments'][0]['state'] == 'observed'


def test_creation_publishes_html_without_ssh_and_older_collection_cannot_lose_it(tmp_path, monkeypatch):
    from oeh_eval.experiment_console import collector as module
    catalog = tmp_path / 'catalog.json';catalog.write_text(json.dumps(CATALOG))
    cfg = {'catalog': str(catalog), 'local_root': str(tmp_path / 'local'), 'media_root': str(tmp_path / 'media'),
           'server_name': 'test', 'campaigns': [], 'baseline': BASELINE}
    instance = Collector(cfg);instance.snapshot = snapshot();older = instance.get()
    def no_remote(*args): raise AssertionError('Local creation must not query SSH')
    monkeypatch.setattr(module, 'collect_gpu', no_remote);monkeypatch.setattr(module, 'collect_campaign', no_remote)
    app = Application(instance);plan = app.preview(request());created = app.create(plan['plan_id'])
    instance.refresh_local()
    assert Path(created['local_html']).is_file()
    instance.publish(older)
    instance.refresh_local()
    assert len(instance.get()['experiments']) == 1 and len(instance.get()['tasks']) == 4
    assert all(t['status'] == 'prepared' for t in instance.get()['tasks'])
