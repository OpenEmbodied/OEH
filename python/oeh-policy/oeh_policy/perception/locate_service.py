"""Review ladder H-PT-g: the perception line's ``Locator`` as the provider behind ``api.locate`` (review.rescue_skills.locate
provider "perception"), as a service on its own GPU.

The policy's environment has neither SAM3 nor pyrualean; the perception environment (r3pyrua) has both. The policy process
sends the projected public observation (three RGB images and the pinned EEF state, nothing else: review_locate.pack) with
the locate call's parameters; one process here keeps one ``Locator`` per attempt (its first look learns the T's and the
pad's colours through SAM3; later observations read them from colour and known shape alone) and answers the reading the
skill asked for. A failure here is a failed measurement (``None``), never a failed episode.

    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.locate_service --socket S --sam3-checkpoint C --library DIR
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import threading
import time

import numpy as np

from . import locate_definition
from .locate_definition import (EXCLUDE_MAX, PAD_LABEL, PAD_SURE, SECONDS, Episodes, ImagesOnly, LiveMasks, plain,  # noqa: F401 - the old names
                                validate_request)
from .review_locate import MAX_PAYLOAD, _exact, _receive, _send, pack, unpack

PROTOCOL = locate_definition.PROTOCOL  # 'oeh.perception-locate.v1', owned by the Service Definition scene.locate
PROMPTS = {'t': ('T-shaped block', 'T-shaped object'), 'target_t': ('T-shaped pad', 'T-shaped sticker', 'T-shaped marker'),
           'car': ('toy car', 'car'), 'electric_toothbrush': ('toothbrush', 'brush'), 'hammer': ('hammer', 'tool'),
           'shoe': ('shoe', 'sneaker'), 'box': ('open box',), 'bowl0': ('bowl',), 'bowl1': ('bowl',), 'bowl2': ('bowl',)}
LABELS_DEFAULT = ('t', 'target_t')
JUDGE_SECONDS = 300  # a request with judge: the reading, then up to two Codex calls (front_judge.SECONDS each)


def locate(path, params, payload, seconds=SECONDS):
    """One reading from the service: (reading or None, the service's note). OSError, ValueError or RuntimeError on failure."""
    validate_request(params)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(max(seconds, JUDGE_SECONDS) if params.get('judge') else seconds)
        connection.connect(path)
        _send(connection, {'protocol': PROTOCOL, 'params': params}, payload)
        answer, _ = _receive(connection)
    if answer.get('error') is not None:
        raise RuntimeError(f"perception locate service: {answer['error']}")
    return answer['result'], answer.get('detail')


def answer(episodes, segmenter, params, observation):
    """The reading for one request: observe this observation with the attempt's locator, then locate."""
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    source = LiveMasks(segmenter, images, {label: PROMPTS[label] for label in locator.labels if label in PROMPTS}) if segmenter is not None else ImagesOnly(images)
    started = time.monotonic()
    locator.observe(params['t'], state, source)
    more = {'exclude': params['exclude']} if 'exclude' in params else {}  # absent: the call is as before
    reading = locator.locate(params['label'], cameras=params['cameras'], near=params['near'], crops=False, **more)
    detail = dict(locator.detail or {})
    reading = episodes.pad(params['attempt'], params['label'], reading, detail, params['t'])
    detail.pop('masks_in', None)
    detail['seconds'] = round(time.monotonic() - started, 3)
    detail['flat_known'] = sorted(locator.flat_colours)
    return plain(reading), plain(detail)


_ImagesOnly = ImagesOnly  # the name the per-task services used before the definition owned it


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        self.request.settimeout(SECONDS)
        try:
            header, payload = _receive(self.request)
            if header.get('protocol') != PROTOCOL:
                raise ValueError('another protocol')
            params = validate_request(header['params'])
            observation = unpack(payload)
            with server.one_at_a_time:
                reading, detail = answer(server.episodes, server.segmenter, params, observation)
            if params.get('judge') and reading is not None and reading.get('yaw'):  # outside the lock: a Codex call takes seconds
                reading['judge'] = judged(server, params, observation, reading)
            reply = {'result': reading, 'detail': detail}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            reply = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, reply)


def judged(server, params, observation, reading):
    """pack (2026-11-02): which way round the item lies, from Codex on crops of this observation (front_judge); the reading's own two ways
    stand. The service's --judge-accounts, else no judge."""
    if not server.judge_accounts:
        return {'rule_heading': None, 'error': 'the service has no --judge-accounts'}
    from . import front_judge
    images = {cam: np.asarray(observation['vision'][cam]['color'])[..., :3] for cam in observation['vision']}
    try:
        return plain(front_judge.judge(images, observation['state'], f"{params['attempt']}|{params['t']}", params['label'], reading['pos'],
                                       float(reading['yaw'][0]['deg']), server.judge_accounts, server.judge_dir))
    except Exception as exc:  # noqa: BLE001 - no judgement, the reading stands
        return {'rule_heading': None, 'error': f'{type(exc).__name__}: {exc}'[:300]}


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    judge_accounts, judge_dir = (), None

    def __init__(self, path, segmenter, episodes):
        self.segmenter, self.episodes, self.one_at_a_time = segmenter, episodes, threading.Lock()
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    parser.add_argument('--sam3-checkpoint', required=True)
    parser.add_argument('--library', required=True, help='the mesh library directory (library.json + library.npz)')
    parser.add_argument('--labels', default=','.join(LABELS_DEFAULT))
    parser.add_argument('--judge-accounts', default='', help='Codex logins for requests with judge, comma-separated (pack); none: no judge')
    parser.add_argument('--judge-dir', default=None, help='where the judge keeps the images it asked about')
    parser.add_argument('--box-two-ways', action='store_true', help="the box's near wall tried long and short (pose_shape_fit.BOX_TWO_WAYS, pack)")
    parser.add_argument('--box-diagonal', action='store_true', help="a box with no near wall gets the prism laid on its pixels (pose_shape_fit.BOX_DIAGONAL, pack)")
    args = parser.parse_args()
    if args.box_two_ways:
        from . import pose_shape_fit
        pose_shape_fit.BOX_TWO_WAYS = True
    if args.box_diagonal:
        from . import pose_shape_fit
        pose_shape_fit.BOX_DIAGONAL = True
    from .pose_library import Library
    from .pose_locate import Locator
    library = Library(args.library)
    labels = [label for label in args.labels.split(',') if label]
    from pyrualean.hosts.sam3_local import shared
    segmenter = shared(args.sam3_checkpoint, 0)  # loaded before the socket exists: no first caller pays for it
    episodes = Episodes(lambda: Locator(labels, library))
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, segmenter, episodes) as service:
        service.judge_accounts, service.judge_dir = tuple(a for a in args.judge_accounts.split(',') if a), args.judge_dir
        print(f'{PROTOCOL} ready on {args.socket} labels {labels}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
