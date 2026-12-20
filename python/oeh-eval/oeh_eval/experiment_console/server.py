"""Loopback-only UI, bounded media serving, and local review-confirm-create API."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import threading
import time
from urllib.parse import unquote, urlparse

from .collector import atomic_json, html_document
from .planner import make_plan, PlanError


def publish_prepared(directory, manifest):
    """Publish a complete directory once; failed writes never become visible experiments."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent.parent / '.pending' / directory.name
    staging.mkdir(parents=True, exist_ok=False)
    try:
        atomic_json(staging / 'manifest.json', manifest)
        with (staging / 'queue.csv').open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=['task', 'category', 'gpu', 'slot', 'order', 'max_step',
                                                       'seed', 'layout', 'start_step_units', 'end_step_units', 'source_sha256'])
            writer.writeheader()
            writer.writerows(manifest['tasks'])
        (staging / 'README.md').write_text(
            '# ' + manifest['name'] + '\n\n状态：已创建，待启动预检；未启动远端进程。\n\n'
            '任务、原生step上限、GPU UUID、WAM角色和代码基线见 manifest.json；每卡/slot顺序见 queue.csv。\n\n'
            '启动前由现有operator准备逐任务policy/settings、public TaskSpec、原生layout哈希和matrix.lock，'
            '验证账号/模型/实测容量并获得独占claim。当前运行中的实验和他人进程不变。\n')
        if directory.exists():
            raise FileExistsError(directory)
        staging.rename(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class Application:
    def __init__(self, collector):
        self.collector = collector
        self.token = secrets.token_urlsafe(32)
        self.plans = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def preview(self, request):
        plan = make_plan(self.collector.get(), request, self.collector.catalog, self.collector.config['baseline'])
        plan_id = secrets.token_hex(16)
        with self.lock:
            self.plans = {k: v for k, v in self.plans.items() if time.monotonic() - v['at'] < 300}
            self.plans[plan_id] = {'request': request, 'plan': plan, 'at': time.monotonic()}
        return {**plan, 'plan_id': plan_id}

    def create(self, plan_id):
        with self.lock:
            prepared = self.plans.get(plan_id)
            if prepared is None or time.monotonic() - prepared['at'] > 300:
                raise PlanError('预览已过期，请重新生成排队方案。')
            current = make_plan(self.collector.get(), prepared['request'], self.collector.catalog,
                                self.collector.config['baseline'])
            if current['fingerprint'] != prepared['plan']['fingerprint']:
                raise PlanError('资源或队列已改变，请查看新的排队方案后再确认。')
            now = datetime.now(timezone.utc)
            slug = re.sub(r'[^a-z0-9-]+', '-', current['name'].lower()).strip('-')[:45] or 'experiment'
            identifier = now.strftime('%Y%m%dT%H%M%SZ') + '-' + slug + '-' + secrets.token_hex(3)
            directory = Path(self.collector.config['local_root']) / 'experiments' / identifier
            manifest = {**current, 'id': identifier, 'created_utc': now.isoformat(), 'status': 'prepared'}
            publish_prepared(directory, manifest)
            self.plans.pop(plan_id)
        return {'id': identifier, 'name': current['name'], 'status': 'prepared', 'remote_jobs_started': 0,
                'manifest': str(directory / 'manifest.json'), 'page_url': '/experiments/' + identifier + '/',
                'local_html': str(Path(self.collector.config['local_root']) / 'pages' / identifier / 'index.html')}

    def background(self):
        while not self.stop.is_set():
            try:
                self.collector.refresh()
            except Exception:
                # Keep the HTTP UI available with visibly dated previous snapshots.
                with self.collector.lock:
                    self.collector.snapshot['resource_error'] = '本地采集异常，保留上次快照'
            self.stop.wait(max(10, self.collector.config.get('poll_seconds', 30)))


class Handler(BaseHTTPRequestHandler):
    server_version = 'OEHConsole/1.0'

    @property
    def app(self):
        return self.server.app

    def log_message(self, format, *args):
        pass

    def valid_host(self):
        return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

    def send(self, code, data, content_type='application/json; charset=utf-8', *, head=False):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self, head=False):
        if not self.valid_host():
            self.send(403, {'error': '仅支持本机访问'}, head=head)
            return
        path = unquote(urlparse(self.path).path)
        snapshot = self.app.collector.get()
        if path == '/api/snapshot':
            self.send(200, snapshot, head=head)
        elif path == '/' or re.fullmatch(r'/experiments/[A-Za-z0-9_-]+/', path):
            experiment = path.split('/')[2] if path.startswith('/experiments/') else None
            if experiment and experiment not in {e['id'] for e in snapshot['experiments']}:
                self.send(404, {'error': '实验不存在'}, head=head)
                return
            document = html_document(snapshot, self.app.collector.catalog, self.app.collector.config['baseline'],
                                     experiment=experiment, csrf_token=self.app.token)
            self.send(200, document.encode(), 'text/html; charset=utf-8', head=head)
        elif re.fullmatch(r'/export/[A-Za-z0-9_-]+\.html', path):
            experiment = path.split('/')[-1][:-5]
            if experiment == 'all':
                experiment = None
            if experiment and experiment not in {e['id'] for e in snapshot['experiments']}:
                self.send(404, {'error': '实验不存在'}, head=head)
                return
            document = html_document(snapshot, self.app.collector.catalog, self.app.collector.config['baseline'], experiment=experiment)
            self.send(200, document.encode(), 'text/html; charset=utf-8', head=head)
        elif path.startswith('/media/'):
            self.serve_media(path, snapshot, head=head)
        else:
            self.send(404, {'error': '不存在'}, head=head)

    def serve_media(self, path, snapshot, *, head=False):
        parts = path.split('/')
        if len(parts) != 4:
            self.send(404, {'error': '视频不存在'}, head=head)
            return
        match = next((t.get('media') for t in snapshot['tasks']
                      if t['experiment_id'] == parts[2] and t['task'] == parts[3] and t.get('media')), None)
        if not match:
            self.send(404, {'error': '视频尚未下载到本地'}, head=head)
            return
        file = Path(match['path']).resolve()
        if not file.is_relative_to(Path(self.app.collector.config['media_root']).resolve()) or not file.is_file():
            self.send(404, {'error': '视频已迁移或不存在'}, head=head)
            return
        size = file.stat().st_size
        start, end, code = 0, size - 1, 200
        requested = self.headers.get('Range')
        if requested:
            found = re.fullmatch(r'bytes=(\d*)-(\d*)', requested)
            if found is None or not any(found.groups()):
                self.send(416, {'error': '不支持的视频范围'}, head=head)
                return
            left, right = found.groups()
            if left:
                start, end = int(left), min(int(right), size - 1) if right else size - 1
            else:
                start = max(0, size - int(right))
            if start >= size or end < start:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        if not head:
            try:
                with file.open('rb') as source:
                    source.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = source.read(min(262144, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        origin = self.headers.get('Origin')
        allowed_origin = {f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}
        if (not self.valid_host() or origin not in allowed_origin or
                not secrets.compare_digest(self.headers.get('X-OEH-Token', ''), self.app.token)):
            self.send(403, {'error': '请从本机控制台执行此操作'})
            return
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            self.send(415, {'error': '需要 JSON 请求'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 65536:
                raise ValueError('请求大小无效')
            request = json.loads(self.rfile.read(length))
            if self.path == '/api/plan':
                self.send(200, self.app.preview(request))
            elif self.path == '/api/experiments':
                if set(request) != {'plan_id'} or not isinstance(request['plan_id'], str):
                    raise PlanError('请先预览具体排队方案。')
                result = self.app.create(request['plan_id'])
                self.app.collector.refresh_local()
                self.send(201, result)
            elif self.path == '/api/refresh':
                threading.Thread(target=self.app.collector.refresh, daemon=True).start()
                self.send(202, {'status': 'refreshing'})
            else:
                self.send(404, {'error': '不存在'})
        except PlanError as exc:
            self.send(409, {'error': str(exc)})
        except (ValueError, TypeError, KeyError):
            self.send(400, {'error': '请求格式不正确'})
        except OSError:
            self.send(507, {'error': '本地记录写入受阻，请检查存储并刷新实验列表。'})


def serve(collector, port=8765):
    app = Application(collector)
    httpd = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    httpd.app = app
    thread = threading.Thread(target=app.background, daemon=True)
    thread.start()
    atomic_json(Path(collector.config['local_root']) / 'server.json',
                {'port': httpd.server_port, 'url': f'http://127.0.0.1:{httpd.server_port}',
                 'started_utc': datetime.now(timezone.utc).isoformat()})
    print(f'OEH Console: http://127.0.0.1:{httpd.server_port}', flush=True)
    try:
        httpd.serve_forever()
    finally:
        app.stop.set()
        httpd.server_close()
