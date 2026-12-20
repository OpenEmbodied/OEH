"""fasten_screws' locate service: locate_service's protocol and per-attempt locators with FastenLocator (colour + table homography on
the head camera, no SAM3). A new file: locate_service is not changed; the worker's perception provider (rescue_locate, provider
"perception") reaches it at its own socket. The request handling is store_laptop's service's without the SAM3 branches.

    python -m oeh_policy.perception.fasten_locate_service --socket S      (CPU only)
"""
from __future__ import annotations

import argparse
import os
import socketserver
import threading
import time

import numpy as np

from . import locate_service as core
from .fasten_locate import FastenLocator
from .review_locate import _receive, _send, unpack


def answer(episodes, params, observation):
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    started = time.monotonic()
    locator.observe(params['t'], state, core._ImagesOnly(images))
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
                reading, detail = answer(server.episodes, params, observation)
            reply = {'result': reading, 'detail': detail}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            reply = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, reply)


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, episodes):
        self.episodes, self.one_at_a_time = episodes, threading.Lock()
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    args = parser.parse_args()
    episodes = core.Episodes(FastenLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, episodes) as service:
        print(f'{core.PROTOCOL} (fasten) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
