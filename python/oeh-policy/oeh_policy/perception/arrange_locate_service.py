"""arrange_largest_number's locate service: locate_service's protocol, request and per-attempt locators, with ArrangeLocator
(digits and pads) in place of the Locator. A new file: locate_service is not changed; the worker's perception provider
(rescue_locate, provider "perception") reaches it at its own socket.

    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.arrange_locate_service --socket S --sam3-checkpoint C
    python -m oeh_policy.perception.arrange_locate_service --socket S --sam3-socket T --looks DIR     (no GPU of its own)

SAM3 answers only the first look of an attempt (the colours); later readings use colour and the known outlines alone. With ``--sam3-socket``
it asks a SAM3 already loaded elsewhere (arrange's own on the H100, /root/wrs/h100-locate/spare2.sock: the PNG's bytes in as
``png_b64``, each prompt's candidates out as box, area and score, no mask); each candidate's mask is then rebuilt inside its box from colour (``box_mask``): the pixels unlike the box's border, the
largest connected piece, kept only when its area is within a factor of two of SAM3's.

Row `perception.locate.arrange` (D10; Provider `locate_arrange`) owns this service; the digit readout's row (D8) names it for the
label `digit values`. The protocol, the request check, `Episodes`, `plain`, `SECONDS` (as `core`), the socket frame, `png_request`,
`_ask` and the two constants come from the Service Definition (`locate_definition`), the objects `locate_service` and
`review_locate` re-export, so nothing on the wire changes; the old names stay. `SharedSam3` and `box_mask` stay here: this
`SharedSam3` reads the head camera only and writes that frame when built, and this `box_mask` takes the box as given (the
definition's casts it to integers).
"""
from __future__ import annotations

import argparse
import os
import socketserver
import threading
import time

import cv2
import numpy as np

from . import digit_read
from . import locate_definition as core
from .arrange_locate import PROMPTS, ArrangeLocator
from .locate_definition import BORDER_PX, UNLIKE_LAB, _ask, png_request  # noqa: F401 - the old names (D10)
from .locate_definition import receive as _receive, send as _send, unpack
from .pose_geometry import TABLE_Z


VALUES_LABEL = 'digit values'  # the model's read of every digit's value (digit_read); a request sends it with judge, for the longer wait


def box_mask(image, box, area):
    """A candidate's mask from its box alone: unlike the border around it, the largest piece; None when that is not about SAM3's area."""
    r0, c0, r1, c1 = box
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


class SharedSam3:
    """The first look's masks from a SAM3 served elsewhere (one JSON line a request, the PNG's bytes in), rebuilt from boxes; head camera only."""

    def __init__(self, sock, looks, images, prompts, name):
        self.images, self.prompts, self.sock, self.found = images, prompts, sock, {}
        os.makedirs(looks, exist_ok=True)
        self.path = os.path.abspath(os.path.join(looks, f'{name}.png'))  # kept as the record of what was asked
        cv2.imwrite(self.path, cv2.cvtColor(images['cam_head'], cv2.COLOR_RGB2BGR))

    def image(self, cam):
        return self.images.get(cam)

    def masks(self, name, cam):
        if cam != 'cam_head':
            return []
        if name not in self.found:
            reply = _ask(self.sock, png_request(self.path, self.prompts[name]))
            if 'error' in reply:
                raise RuntimeError(f"sam3: {reply['error']}")
            out = []
            for prompt in self.prompts[name]:
                for c in reply['candidates'].get(prompt, []):
                    mask = box_mask(self.images['cam_head'], c['box'], c['area'])
                    if mask is not None:
                        out.append((mask, float(c['score'])))
            self.found[name] = out
        return self.found[name]


def answer(episodes, segmenter, params, observation, shared=None):
    from .locate_definition import ImagesOnly, LiveMasks
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    state = {key: np.asarray(value, dtype=float) for key, value in observation['state'].items()}
    locator = episodes.of(params['attempt'])
    learned = locator.reader.digit_model is not None and locator.reader.pad_model is not None
    if learned:
        source = ImagesOnly(images)
    elif shared is not None:
        name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in f"{params['attempt'][-100:]}_{params['t']}")  # the step kept: each look its own file
        source = SharedSam3(shared['socket'], shared['looks'], images, PROMPTS, name)
    else:
        source = LiveMasks(segmenter, images, PROMPTS) if segmenter is not None else ImagesOnly(images)
    started = time.monotonic()
    locator.observe(params['t'], state, source)
    reading = locator.locate(params['label'], cameras=params['cameras'], near=params['near'], crops=False)
    detail = dict(locator.detail or {})
    detail['seconds'] = round(time.monotonic() - started, 3)
    detail['flat_known'] = sorted(locator.flat_colours)
    return core.plain(reading), core.plain(detail)


def letter_shapes(server, params, observation):
    """The observation's head image with the locate's digit shapes lettered, written beside the first looks: (shapes, path, detail).
    The attempt's first look runs under the service's lock as every reading does; the fitting of the shapes does not (it reads only this
    attempt's locator, whose requests come one at a time, and took about 110 s on an image with 16 shapes: three trials on one service
    then lost readings to the client's 60 s wait)."""
    images = {cam: np.ascontiguousarray(np.asarray(observation['vision'][cam]['color'])[..., :3].astype(np.uint8)) for cam in observation['vision']}
    with server.one_at_a_time:
        answer(server.episodes, server.segmenter, {**params, 'label': 'pads', 'cameras': None, 'near': None}, observation, server.shared)  # the first look, if not yet
        locator = server.episodes.of(params['attempt'])
    shapes, marked = digit_read.lettered(locator, images['cam_head'])
    folder = server.read_dir or (server.shared or {}).get('looks') or '/tmp'
    os.makedirs(folder, exist_ok=True)
    name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in f"{params['attempt'][-100:]}_{params['t']}")
    path = os.path.abspath(os.path.join(folder, f'{name}-values.png'))
    cv2.imwrite(path, marked)
    return shapes, path, {'shapes': {letter: s['pos'] for letter, s in shapes.items()}, 'flat_known': sorted(locator.flat_colours)}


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
            if params['label'] == VALUES_LABEL:  # round 8: the model's read of the lettered head image (digit_read), one session at a time
                shapes, path, detail = letter_shapes(server, params, observation)
                with server.one_read:  # outside the locate lock: a read takes tens of seconds
                    reading = digit_read.read(shapes, path, server.read_accounts, TABLE_Z)
                detail['read'] = {k: v for k, v in reading['judge'].items() if k != 'failed'}
            else:
                with server.one_at_a_time:
                    reading, detail = answer(server.episodes, server.segmenter, params, observation, server.shared)
            reply = {'result': reading, 'detail': detail}
        except Exception as exc:  # noqa: BLE001 - an answer, for one request; the service goes on
            reply = {'error': f'{type(exc).__name__}: {exc}'[:400]}
        _send(self.request, reply)


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, segmenter, episodes, shared=None, read_accounts=(), read_dir=None):
        self.segmenter, self.episodes, self.one_at_a_time, self.shared = segmenter, episodes, threading.Lock(), shared
        self.read_accounts, self.read_dir, self.one_read = tuple(read_accounts), read_dir, threading.Lock()
        super().__init__(path, _Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--socket', required=True)
    parser.add_argument('--sam3-checkpoint', help='load SAM3 here (one GPU)')
    parser.add_argument('--sam3-socket', help="ask a SAM3 served elsewhere instead (sam3_serve's protocol)")
    parser.add_argument('--looks', help='where the first looks are written for --sam3-socket to read')
    parser.add_argument('--read-accounts', default='', help="Codex logins for the label 'digit values', comma-separated; none: that label reads nothing")
    parser.add_argument('--read-dir', default=None, help='where the lettered images of those reads are kept (default: --looks)')
    args = parser.parse_args()
    if (args.sam3_checkpoint is None) == (args.sam3_socket is None) or (args.sam3_socket and not args.looks):
        parser.error('either --sam3-checkpoint, or --sam3-socket with --looks')
    segmenter, shared = None, None
    if args.sam3_checkpoint:
        from pyrualean.hosts.sam3_local import shared as load
        segmenter = load(args.sam3_checkpoint, 0)
    else:
        shared = {'socket': args.sam3_socket, 'looks': args.looks}
    episodes = core.Episodes(ArrangeLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    accounts = tuple(a for a in args.read_accounts.split(',') if a)
    with Service(args.socket, segmenter, episodes, shared, accounts, args.read_dir) as service:
        print(f'{core.PROTOCOL} (arrange) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
