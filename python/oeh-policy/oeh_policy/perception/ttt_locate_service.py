"""play_tic_tac_toe's board locate service (exp/play_tic_tac_toe-r1): locate_service's protocol, request and per-attempt locators, with
TttLocator in place of the Locator. CPU only: the board, cells, rings and crosses come from colour and shape on the head image
(ttt_locate.py); no SAM3 is asked. The worker's perception provider (rescue_locate, provider "perception") reaches it at its own socket.

    python -m oeh_policy.perception.ttt_locate_service --socket S
"""
from __future__ import annotations

import argparse
import os
import socketserver
import threading
import time

import numpy as np

from . import locate_definition as core
from .locate_definition import receive as _receive, send as _send, unpack
from .ttt_locate import TttLocator


class Images:
    def __init__(self, images):
        self.images = images


def answer(episodes, params, observation, shared=None):
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    started = time.monotonic()
    locator.observe(params['t'], state, Images(images))
    reading = locator.locate(params['label'], cameras=params['cameras'], near=params['near'], crops=False)
    detail = dict(locator.detail or {})
    detail['seconds'] = round(time.monotonic() - started, 3)
    return core.plain(reading), core.plain(detail)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        self.request.settimeout(core.SECONDS)
        try:
            header, payload = _receive(self.request)
            if header.get('protocol') != core.PROTOCOL:
                raise ValueError('another protocol')
            params = core.validate_request(header['params'])
            observation = unpack(payload)
            with server.one_at_a_time:
                reading, detail = answer(server.episodes, params, observation, server.shared)
            reply = {'result': reading, 'detail': detail}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            reply = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, reply)


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, episodes, shared):
        self.episodes, self.one_at_a_time, self.shared = episodes, threading.Lock(), shared
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    args = parser.parse_args()
    episodes = core.Episodes(TttLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, episodes, {}) as service:
        print(f'{core.PROTOCOL} (board) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
