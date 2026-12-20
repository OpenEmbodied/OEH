"""Trusted read-only adapters, local media bindings and atomic offline HTML exports."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import quote

from .planner import annotate_cards, fingerprint


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_config(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    value['repo_root'] = str((path.parent / value.get('repo_root', '../..')).resolve())
    for key in ('local_root', 'media_root', 'catalog'):
        value[key] = str((path.parent / value[key]).resolve())
    value['config_file'] = str(path)
    return value


def ssh_json(config, source):
    ssh = config['ssh']
    argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-o', 'ConnectTimeout=10',
            '-i', str(Path(ssh['identity_file']).expanduser()), '-p', str(ssh['port']), ssh['target'], 'python3 -']
    result = subprocess.run(argv, input=source, capture_output=True, text=True, timeout=35)
    if result.returncode:
        raise RuntimeError('SSH telemetry failed: ' + result.stderr.strip()[-300:])
    return json.loads(result.stdout)


def collect_gpu(config):
    settings = {'campaigns': config['campaigns'], 'owned_roots': config.get('owned_roots', ['/root/xy'])}
    source = 'CONFIG = ' + repr(settings) + '\n' + Path(__file__).with_name('remote_probe.py').read_text()
    return ssh_json(config, source)


def collect_campaign(config, campaign):
    if not campaign.get('monitor_script'):
        source = ('CONFIG = ' + repr({'remote_root': campaign['remote_root']}) + '\n' +
                  Path(__file__).with_name('telemetry.py').read_text() + '\n' +
                  Path(__file__).with_name('remote_campaign.py').read_text())
        return ssh_json(config, source)
    script = Path(config['repo_root']) / campaign['monitor_script']
    out = Path(config['local_root']) / 'adapter' / campaign['id']
    result = subprocess.run([sys.executable, str(script), '--out', str(out)], cwd=config['repo_root'],
                            capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise RuntimeError('Campaign adapter failed (' + campaign['id'] + ')')
    # Existing adapters emit artifact path followed by one JSON result. Avoid importing
    # campaign operators with side effects or changing their frozen remote runtime.
    rows = [line for line in result.stdout.splitlines() if line.startswith('{')]
    if not rows:
        raise RuntimeError('Campaign adapter returned no snapshot')
    # Only our adapter cache is rotated; source evidence and trajectory media are untouched.
    for stale in sorted(out.glob('status-*.json'), reverse=True)[48:]:
        stale.unlink(missing_ok=True)
        stale.with_suffix('.csv').unlink(missing_ok=True)
    return json.loads(rows[-1])


def media_binding(root, campaign, task, status):
    if status not in {'success', 'failure', 'aborted', 'cancelled', 'interrupted'}:
        return None
    namespace = campaign.get('media_namespace', campaign['id'])
    directory = Path(root) / task / namespace
    candidates = sorted(directory.glob('**/videos/head-left_wrist-right_wrist*.mp4'))
    candidates = [p for p in candidates if p.resolve().is_file() and p.resolve().is_relative_to(Path(root).resolve())]
    if len({p.parent.parent.resolve() for p in candidates}) > 1:
        return None  # Multiple attempts/layouts must not silently bind an older video.
    candidates.sort(key=lambda p: ('partial' in p.name, str(p)))
    for path in candidates:
        resolved = path.resolve()
        if resolved.is_file() and resolved.is_relative_to(Path(root).resolve()):
            return {'path': str(resolved), 'local_uri': resolved.as_uri(),
                    'url': '/media/' + quote(campaign['id'], safe='') + '/' + quote(task, safe=''),
                    'partial': 'partial' in path.name, 'bytes': resolved.stat().st_size,
                    'cameras': ['head', 'left_wrist', 'right_wrist']}
    return None


def html_document(snapshot, catalog, baseline, *, experiment=None, csrf_token=''):
    web = Path(__file__).with_name('web')
    data = dict(snapshot)
    if experiment:
        data['selected_experiment'] = experiment
    bootstrap = json.dumps({'snapshot': data, 'catalog': catalog, 'baseline': baseline, 'csrf': csrf_token},
                           ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    return (web / 'index.html').read_text().replace('/*__STYLE__*/', (web / 'style.css').read_text()).replace(
        '/*__BOOTSTRAP__*/', 'window.OEH = ' + bootstrap + ';').replace('/*__APP__*/', (web / 'app.js').read_text())


class Collector:
    def __init__(self, config):
        self.config = config
        self.catalog = json.loads(Path(config['catalog']).read_text())
        self.lock = threading.RLock()
        self.refresh_lock = threading.Lock()
        self.snapshot = {'schema': 'oeh.console.snapshot.v1', 'tasks': [], 'gpus': [], 'experiments': [],
                         'resource_error': '正在读取服务器状态', 'errors': [], 'revision': 'initial'}
        cached = Path(config['local_root']) / 'snapshot.json'
        if cached.exists():
            self.snapshot = json.loads(cached.read_text())
            self.snapshot['resource_error'] = '正在验证本地缓存，请稍候'

    def get(self):
        with self.lock:
            return json.loads(json.dumps(self.snapshot))

    def refresh(self):
        if not self.refresh_lock.acquire(blocking=False):
            return False
        try:
            if self.config.get('config_file'):
                # Trusted local registration only; HTTP requests cannot supply commands,
                # SSH targets or paths. Resource policy changes require a service restart.
                registered = json.loads(Path(self.config['config_file']).read_text())
                self.config['campaigns'] = registered['campaigns']
            old = self.get()
            errors = []
            tasks, experiments = [], []
            with ThreadPoolExecutor(max_workers=4) as pool:
                gpu_future = pool.submit(collect_gpu, self.config)
                futures = [(c, pool.submit(collect_campaign, self.config, c)) for c in self.config['campaigns']]
                try:
                    gpu = gpu_future.result()
                    resource_error = None
                except Exception as exc:
                    gpu = {'captured_utc': old.get('gpu_captured_utc'), 'gpus': old.get('gpus', [])}
                    resource_error = type(exc).__name__ + ': GPU 采集失败，保留上次快照'
                    errors.append(resource_error)
                for campaign, future in futures:
                    try:
                        value = future.result()
                        campaign_tasks = []
                        for row in value['tasks']:
                            task = {**row, 'experiment_id': campaign['id'], 'gpu': row.get('group'),
                                    'wam_gpu': campaign.get('wam_gpu', 7),
                                    'media': media_binding(self.config['media_root'], campaign, row['task'], row['status'])}
                            campaign_tasks.append(task)
                        captured = value['captured_utc']
                        error = None
                    except Exception as exc:
                        campaign_tasks = [t for t in old.get('tasks', []) if t['experiment_id'] == campaign['id']]
                        previous = next((e for e in old.get('experiments', []) if e['id'] == campaign['id']), {})
                        captured = previous.get('captured_utc')
                        error = type(exc).__name__ + ': 任务采集失败，保留上次快照'
                        errors.append(campaign['id'] + ': ' + error)
                    tasks.extend(campaign_tasks)
                    experiments.append({'id': campaign['id'], 'name': campaign['name'], 'captured_utc': captured,
                                        'error': error, 'state': 'observed', 'runtime_pin': campaign.get('runtime_pin'),
                                        'page_url': '/experiments/' + quote(campaign['id'], safe='') + '/'})
            cards = annotate_cards(gpu['gpus'], tasks, self.config)
            if resource_error:
                for card in cards:
                    card.update(selectable=False, free_slots_now=0, blocked_reason='状态采集失败')
            snapshot = {'schema': 'oeh.console.snapshot.v1', 'server_name': self.config['server_name'],
                        'captured_utc': datetime.now(timezone.utc).isoformat(), 'gpu_captured_utc': gpu['captured_utc'],
                        'resource_error': resource_error, 'errors': errors, 'experiments': experiments,
                        'tasks': tasks, 'gpus': cards, 'poll_seconds': self.config.get('poll_seconds', 30)}
            snapshot['wam_reserve_mib'] = self.config.get('wam_reserve_mib', 26000)
            snapshot['headroom_mib'] = self.config.get('headroom_mib', 2048)
            self.publish(snapshot)
            return True
        finally:
            self.refresh_lock.release()

    def refresh_local(self):
        """A local queue creation never waits for SSH or races an older background snapshot."""
        with self.lock:
            snapshot = self.get()
            snapshot['captured_utc'] = datetime.now(timezone.utc).isoformat()
            self.publish(snapshot)

    def publish(self, snapshot):
        with self.lock:
            previous_drafts = {e['id'] for e in snapshot['experiments'] if e.get('state') == 'prepared'}
            snapshot['experiments'] = [e for e in snapshot['experiments'] if e.get('state') != 'prepared']
            snapshot['tasks'] = [t for t in snapshot['tasks'] if t['experiment_id'] not in previous_drafts]
            observed = {e['id'] for e in snapshot['experiments']}
            # Discover durable local creations at commit time, even if this remote
            # collection began before their confirmation. Never double-count a
            # prepared experiment after the same id has been registered remotely.
            for path in sorted((Path(self.config['local_root']) / 'experiments').glob('*/manifest.json')):
                experiment_id = path.parent.name
                if experiment_id in observed:
                    continue
                plan = json.loads(path.read_text())
                snapshot['experiments'].append({'id': experiment_id, 'name': plan['name'], 'state': 'prepared',
                    'captured_utc': plan['created_utc'], 'page_url': '/experiments/' + experiment_id + '/',
                    'runtime_pin': plan['baseline']['runtime_source_pin']})
                for row in plan['tasks']:
                    snapshot['tasks'].append({'task': row['task'], 'experiment_id': experiment_id, 'status': 'prepared',
                        'gpu': row['gpu'], 'wam_gpu': plan['wam_gpu'], 'slot': row['slot'], 'cap': row['max_step'], 'steps': None,
                        'total_tokens': None, 'confirmed_resets': None, 'media': None})
            snapshot.pop('revision', None)
            snapshot['revision'] = fingerprint(snapshot)
            self.snapshot = snapshot
            atomic_json(Path(self.config['local_root']) / 'snapshot.json', snapshot)
            self.export(snapshot)

    def export(self, snapshot):
        root = Path(self.config['local_root'])
        pages = [(root / 'index.html', None)] + [(root / 'pages' / e['id'] / 'index.html', e['id']) for e in snapshot['experiments']]
        for path, experiment in pages:
            path.parent.mkdir(parents=True, exist_ok=True)
            document = html_document(snapshot, self.catalog, self.config['baseline'], experiment=experiment)
            temporary = path.with_suffix('.html.tmp')
            temporary.write_text(document)
            temporary.replace(path)
