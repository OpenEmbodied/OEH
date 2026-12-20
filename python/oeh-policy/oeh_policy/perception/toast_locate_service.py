"""make_toast's locate service: locate_service's protocol, request and per-attempt locators, with ToastLocator (the toaster, its openings, the slices) in place of
the Locator. A new file: locate_service is not changed; the worker's perception provider (rescue_locate, provider "perception") reaches it at its
own socket. Its request handling is hang_mugs' service's (exp/hang-mugs 408cbbe4, perception/hang_locate_service.py), copied: that line is not in
this tree yet.

    python -m oeh_policy.perception.toast_locate_service --socket S --sam3-socket T --looks DIR      (CPU; SAM3 served elsewhere)
    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.toast_locate_service --socket S --sam3-checkpoint C

Like hang_mugs', this one asks SAM3 at every observation it reads (slices move, stand in openings, fall; the table and light change in random): one request per observation and prompt group, the PNG's bytes in as ``png_b64``, each prompt's
candidates out as box, area and score, no mask (the protocol of the SAM3 served from the H100, /root/wrs/h100-locate/); each candidate's mask is
rebuilt inside its box from colour (``box_mask``): the pixels unlike the box's border, the largest connected piece, kept only when its area is
within a factor of two of SAM3's.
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

from . import locate_service as core
from .toast_locate import PROMPTS, ToastLocator
from .review_locate import _receive, _send, unpack

BORDER_PX = 3
UNLIKE_LAB = 12.0  # a pixel this far (Lab) from the border's median is the object's


def box_mask(image, box, area):
    """A candidate's mask from its box alone: unlike the border around it, the largest piece; None when that is not about SAM3's area."""
    r0, c0, r1, c1 = (int(v) for v in box)
    h, w = image.shape[:2]
    a0, b0, a1, b1 = max(0, r0 - BORDER_PX), max(0, c0 - BORDER_PX), min(h, r1 + BORDER_PX), min(w, c1 + BORDER_PX)
    lab = cv2.cvtColor(np.ascontiguousarray(image[a0:a1, b0:b1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    inner = np.zeros(lab.shape[:2], bool)
    inner[r0 - a0:r1 - a0, c0 - b0:c1 - b0] = True
    if (~inner).sum() < 8:
        return None
    border = np.median(lab[~inner], axis=0)
    unlike = (np.linalg.norm(lab - border, axis=2) > UNLIKE_LAB) & inner
    count, labels, stats, _ = cv2.connectedComponentsWithStats(unlike.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    piece = labels == k
    if not 0.5 * area <= piece.sum() <= 2.0 * area:
        return None
    mask = np.zeros((h, w), bool)
    mask[a0:a1, b0:b1] = piece
    return mask


def whole_box(image, box):
    r0, c0, r1, c1 = (int(v) for v in box)
    mask = np.zeros(image.shape[:2], bool)
    mask[max(0, r0):max(0, r1), max(0, c0):max(0, c1)] = True
    return mask if mask.any() else None


def png_request(path, prompts):
    """The request with the image's bytes, not its path: the server runs on another machine (the H100)."""
    with open(path, 'rb') as png:
        return {'png_b64': base64.b64encode(png.read()).decode(), 'prompts': list(prompts)}


def _ask(path, request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(core.SECONDS)
        conn.connect(path)
        with conn.makefile('rw') as stream:
            stream.write(json.dumps(request) + '\n')
            stream.flush()
            return json.loads(stream.readline())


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
                    if mask is None and name == 'bread':
                        mask = whole_box(self.images[cam], c['box'])  # ToastLocator cuts a slice's pixels from its box by the bread's colour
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
    episodes = core.Episodes(ToastLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, segmenter, episodes, shared) as service:
        print(f'{core.PROTOCOL} (toast) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
