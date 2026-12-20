"""Review ladder L3: the read-only `locate` of perception/public_locate.py as a service on its own GPU.

The policy's environment has neither SAM3 nor pyrualean, and a model per runner would cost three loads and their memory. The
policy process sends a projected public observation (three RGB images and the pinned EEF state, nothing else) over a Unix
socket; one process in the perception environment answers with the same `locate`, one request at a time. A failure here
is a failed measurement, never a failed episode (oeh_policy.review_progress).

    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.review_locate --socket S --sam3-checkpoint C
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import socketserver
import struct
import threading
from types import SimpleNamespace

import numpy as np

from ..contracts import CAMERAS, STATE
from .locate_definition import MAX_HEADER, MAX_PAYLOAD, unpack  # noqa: F401 - the frame lives in the definition (D2)
from .locate_definition import exact as _exact, receive as _receive, send as _send  # noqa: F401
from .public_locate import PublicRGBLocator, public_observation, validate_params

PROTOCOL = 'oeh.review-locate.v1'
SECONDS = 20


def pack(observation):
    public = public_observation(observation)
    buffer = io.BytesIO()
    np.savez(buffer, **{f'vision_{camera}': public['vision'][camera]['color'] for camera in CAMERAS},
             **{f'state_{key}': public['state'][key] for key in STATE})
    return buffer.getvalue()


def locate(path, params, payload, seconds=SECONDS):
    """One measurement from the service; every failure raises (OSError, ValueError or RuntimeError)."""
    validate_params(params)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(seconds)
        connection.connect(path)
        _send(connection, {'protocol': PROTOCOL, 'params': params}, payload)
        answer, _ = _receive(connection)
    if answer.get('error') is not None:
        raise RuntimeError(f"locate service: {answer['error']}")
    return answer['result']


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        self.request.settimeout(SECONDS)
        try:
            header, payload = _receive(self.request)
            if header.get('protocol') != PROTOCOL:
                raise ValueError('another protocol')
            validate_params(header['params'])
            observation = unpack(payload)
            with server.one_at_a_time:
                locator = PublicRGBLocator(SimpleNamespace(observation=observation, cfg={}), sam3=server.segmenter,
                                           locate=server.measure)
                answer = {'result': locator(header['params'])}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            answer = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, answer)


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, segmenter, measure):
        self.segmenter, self.measure, self.one_at_a_time = segmenter, measure, threading.Lock()
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    parser.add_argument('--sam3-checkpoint', required=True)
    args = parser.parse_args()
    from pyrualean.hosts.robodojo_tools import locate as measure
    from pyrualean.hosts.sam3_local import shared
    segmenter = shared(args.sam3_checkpoint, 0)  # loaded before the socket exists: no first caller pays for it
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, segmenter, measure) as service:
        print(f'{PROTOCOL} ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
