"""python -m oeh_eval.experiment_console --config experiments/console/config.json"""
import argparse
import json
from pathlib import Path
import posixpath
import re

from .collector import Collector, load_config, atomic_json
from .server import serve


def main():
    parser = argparse.ArgumentParser(description='Local OEH GPU/task console and experiment queue planner')
    parser.add_argument('--config', required=True)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--once', action='store_true', help='Collect once and export standalone HTML without an HTTP server')
    parser.add_argument('--register-root', help='Register a prepared remote experiment directory; does not start it')
    parser.add_argument('--id', help='Unique experiment id when registering')
    parser.add_argument('--name', help='Display name when registering')
    parser.add_argument('--media-namespace', help='Exact local archive namespace, defaults to experiment id')
    args = parser.parse_args()
    if args.register_root:
        config = json.loads(Path(args.config).read_text())
        if not args.id or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', args.id) or not args.name:
            parser.error('--register-root requires --id (letters, digits, _ or -) and --name')
        remote_root = posixpath.normpath(args.register_root)
        if not any(Path(remote_root).is_relative_to(Path(p)) for p in config.get('owned_roots', ['/root/xy'])):
            parser.error('remote experiment must be inside an owned root')
        if any(c['id'] == args.id for c in config['campaigns']):
            parser.error('experiment id is already registered')
        if args.media_namespace and not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', args.media_namespace):
            parser.error('media namespace must contain only letters, digits, _ or -')
        config['campaigns'].append({'id': args.id, 'name': args.name, 'remote_root': remote_root,
                                    'media_namespace': args.media_namespace or args.id})
        atomic_json(Path(args.config), config)
        print('Registered; the running console discovers it at its next refresh. No remote jobs started.')
        return
    collector = Collector(load_config(args.config))
    if args.once:
        collector.refresh()
        print(collector.config['local_root'] + '/index.html')
    else:
        serve(collector, args.port)


if __name__ == '__main__':
    main()
