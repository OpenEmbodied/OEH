"""hang_mugs' locate service: locate_service's protocol, request and per-attempt locators, with HangLocator (mugs and the mug tree) in place of
the Locator. A new file: locate_service is not changed; the worker's perception provider (rescue_locate, provider "perception") reaches it at its
own socket.

    python -m oeh_policy.perception.hang_locate_service --socket S --sam3-socket T --looks DIR      (CPU; SAM3 served elsewhere)
    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.hang_locate_service --socket S --sam3-checkpoint C

Unlike the digit and T locates, which learn colours at a first look, this one asks SAM3 at every observation it reads (mugs move, hang and fall;
their colours change under random light): one request per observation and prompt group, the PNG's bytes in as ``png_b64``, each prompt's
candidates out as box, area and score, no mask (the protocol of the SAM3 served from the H100, /root/wrs/h100-locate/); each candidate's mask is
rebuilt inside its box from colour (``box_mask``): the pixels unlike the box's border, the largest connected piece, kept only when its area is
within a factor of two of SAM3's.

Row `perception.locate.hang` (D9; Provider `locate_hang`) owns this service. The protocol, the request check, `Episodes`, `plain`,
`SECONDS` (as `core`), the socket frame, `box_mask`, `png_request`, `_ask` and the two constants come from the Service Definition
(`locate_definition`): the objects `locate_service` and `review_locate` re-exported, and the same code as this file's former copies, so
nothing on the wire changes; the old names stay. `SharedSam3` stays here: it is the definition's code but for the bread fallback (no
hang label is bread). `base64`, `json` and `socket` stay imported though nothing here uses them now: the hang branches (exp/hang-wallx,
exp/hang-mugs, exp/hang-online) add an import beside them and use `json`, and removing them would be a merge conflict there.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import socketserver
import threading
import time

import cv2
import numpy as np

from . import locate_definition as core
from .hang_locate import PROMPTS, HangLocator
from .locate_definition import BORDER_PX, UNLIKE_LAB, _ask, box_mask, png_request  # noqa: F401 - the old names (D9)
from .locate_definition import receive as _receive, send as _send, unpack


class SharedSam3:
    """This observation's masks from a SAM3 served elsewhere, rebuilt from boxes; asked once per camera and prompt group, when first needed."""

    def __init__(self, sock, looks, images, prompts, name):
        self.images, self.prompts, self.sock, self.looks, self.name, self.found = images, prompts, sock, looks, name, {}
        os.makedirs(looks, exist_ok=True)

    def image(self, cam):
        return self.images.get(cam)

    def masks(self, name, cam):
        if cam not in self.images:
            return []
        if (name, cam) not in self.found:
            path = os.path.abspath(os.path.join(self.looks, f'{self.name}_{cam}.png'))  # kept as the record of what was asked
            if not os.path.exists(path):
                cv2.imwrite(path, cv2.cvtColor(self.images[cam], cv2.COLOR_RGB2BGR))
            reply = _ask(self.sock, png_request(path, self.prompts[name]))
            if 'error' in reply:
                raise RuntimeError(f"sam3: {reply['error']}")
            out = []
            for prompt in self.prompts[name]:
                for c in reply['candidates'].get(prompt, []):
                    mask = box_mask(self.images[cam], c['box'], c['area'])
                    if mask is not None:
                        out.append((mask, float(c['score'])))
            self.found[(name, cam)] = out
        return self.found[(name, cam)]


def answer(episodes, segmenter, params, observation, shared=None):
    from .locate_definition import ImagesOnly, LiveMasks
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    if shared is not None:
        name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in f"{params['attempt']}_{params['t']}")[:120]
        source = SharedSam3(shared['socket'], shared['looks'], images, PROMPTS, name)
    elif segmenter is not None:
        source = LiveMasks(segmenter, images, PROMPTS)
    else:
        source = ImagesOnly(images)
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
                reading, detail = answer(server.episodes, server.segmenter, params, observation, server.shared)
            reply = {'result': reading, 'detail': detail}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            reply = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, reply)


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, segmenter, episodes, shared=None):
        self.segmenter, self.episodes, self.one_at_a_time, self.shared = segmenter, episodes, threading.Lock(), shared
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    parser.add_argument('--sam3-checkpoint', help='load SAM3 here (one GPU)')
    parser.add_argument('--sam3-socket', help="ask a SAM3 served elsewhere instead (sam3_serve's protocol, png_b64)")
    parser.add_argument('--looks', help='where the images sent to SAM3 are kept')
    args = parser.parse_args()
    if (args.sam3_checkpoint is None) == (args.sam3_socket is None) or (args.sam3_socket and not args.looks):
        parser.error('either --sam3-checkpoint, or --sam3-socket with --looks')
    segmenter, shared = None, None
    if args.sam3_checkpoint:
        from pyrualean.hosts.sam3_local import shared as load
        segmenter = load(args.sam3_checkpoint, 0)
    else:
        shared = {'socket': args.sam3_socket, 'looks': args.looks}
    episodes = core.Episodes(HangLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, segmenter, episodes, shared) as service:
        print(f'{core.PROTOCOL} (hang) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
