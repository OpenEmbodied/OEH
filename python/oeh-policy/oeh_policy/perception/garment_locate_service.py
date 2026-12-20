"""fold_clothes' locate service: locate_service's protocol, request and per-attempt locators, with GarmentLocator in place of the Locator. A new
file: locate_service is not changed; the worker's perception provider (rescue_locate, provider "perception") reaches it at its own socket.
SAM3 is served elsewhere and asked once per observation (SharedSam3 and box_mask, make_toast's code).
Since D4 (row perception.locate.garment) every shared helper comes from the Service Definition (locate_definition): the protocol, the
request check, the socket frame and Episodes (the objects locate_service and review_locate gave), look_name (moved there from
block_locate_service) and SharedSam3 (toast_locate_service's code, copied there; the two are pinned to each other by a test).

    python -m oeh_policy.perception.garment_locate_service --socket S --sam3-socket T --looks DIR      (CPU; SAM3 served elsewhere)
"""
from __future__ import annotations

import argparse
import os
import socketserver
import threading
import time

import numpy as np

from . import locate_definition as core
from .garment_locate import PROMPTS, GarmentLocator
from .locate_definition import SharedSam3, look_name, receive as _receive, send as _send, unpack  # look_name: the step in the saved frame's name


def answer(episodes, params, observation, shared):
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    name = look_name(params['attempt'], params['t'])
    source = SharedSam3(shared['socket'], shared['looks'], images, PROMPTS, name)
    started = time.monotonic()
    locator.observe(params['t'], state, source)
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
    parser.add_argument('--sam3-socket', required=True, help="a SAM3 served elsewhere (sam3_serve's protocol, png_b64)")
    parser.add_argument('--looks', required=True, help='where the images sent to SAM3 are kept')
    args = parser.parse_args()
    episodes = core.Episodes(GarmentLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, episodes, {'socket': args.sam3_socket, 'looks': args.looks}) as service:
        print(f'{core.PROTOCOL} (garment) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
