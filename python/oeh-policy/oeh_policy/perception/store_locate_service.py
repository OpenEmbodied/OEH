"""store_laptop_and_headphones' locate service: locate_service's protocol, request and per-attempt locators, with StoreLocator (the rack, its slot
from a wrist camera, the laptop, the headphones and their stand) in place of the Locator. A new file: locate_service is not changed; the worker's
perception provider (rescue_locate, provider "perception") reaches it at its own socket. Its request handling is make_toast's service's
(exp/make-toast fd2942ea, perception/toast_locate_service.py; hang_mugs' before it), copied: neither line is in this tree yet.

    python -m oeh_policy.perception.store_locate_service --socket S --sam3-socket T --looks DIR      (CPU; SAM3 served elsewhere)
    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.perception.store_locate_service --socket S --sam3-checkpoint C

SAM3 is asked once per observation, camera and prompt group, only when a reading needs masks (the head camera's rack, laptop, headphones and
stand; the wrist slot reading uses no masks); the PNG's bytes in as ``png_b64``, each prompt's candidates out as box, area and score, no mask
(the protocol of the SAM3 served from the H100, /root/wrs/h100-locate/); each candidate's mask is rebuilt inside its box from colour
(``box_mask``): the pixels unlike the box's border, the largest connected piece, kept only when its area is within a factor of two of SAM3's.
The rack's candidates instead take every pixel unlike the border (``box_unlike``), the post's and the headphones' their filled box (``box_filled``).

Since D6 (row perception.locate.store) the shared helpers come from the Service Definition (locate_definition): the protocol, the request
check, the socket frame and Episodes (the objects locate_service and review_locate gave), and box_mask, png_request, _ask, BORDER_PX,
UNLIKE_LAB and look_name (this module's own copies were the definition's code; the old names stay). SharedSam3 stays here: it picks the mask
by label (box_unlike, box_filled, box_mask) where the definition's takes box_mask with make_toast's bread fallback.
"""
from __future__ import annotations

import argparse
import os
import socketserver
import threading
import time

import cv2
import numpy as np

from . import locate_definition as core
from .store_locate import PROMPTS, StoreLocator
from .locate_definition import receive as _receive, send as _send, unpack
# D6: this module's copies of these were the definition's code; the old names stay (test_store_locate.py, review-ladder store/tools/sam3_calib.py)
from .locate_definition import BORDER_PX, UNLIKE_LAB, _ask, box_mask, look_name, png_request

BOX_FILLED = ("pole", "headset")  # read from the box itself, filled: the post's top corner and the band's top row (round 2 step 2's offline
# reading, 12 of 12 posts). Rebuilt from colour, the thin post on a coloured table and the held headphones with the hand over them gave no piece
# within twice SAM3's area: out-ht1 read no post in 3 of 7 first looks and no headphones in 4 of 4 hang reads, at scores 0.68-0.98


def box_filled(image, box, area=None):
    """A candidate's box as its mask."""
    r0, c0, r1, c1 = (int(round(v)) for v in box)
    h, w = image.shape[:2]
    mask = np.zeros((h, w), bool)
    mask[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] = True
    return mask if mask.any() else None


def box_unlike(image, box, area=None):
    """The rack's mask from its box: every pixel unlike the border around it. Its white plate on the pale table and its wooden walls come apart
    and a hand may cover part of it, so neither the largest piece nor SAM3's area holds; the outline fit (store_locate.rack_fit) takes all."""
    r0, c0, r1, c1 = (int(v) for v in box)
    h, w = image.shape[:2]
    a0, b0, a1, b1 = max(0, r0 - BORDER_PX), max(0, c0 - BORDER_PX), min(h, r1 + BORDER_PX), min(w, c1 + BORDER_PX)
    lab = cv2.cvtColor(np.ascontiguousarray(image[a0:a1, b0:b1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    inner = np.zeros(lab.shape[:2], bool)
    inner[r0 - a0:r1 - a0, c0 - b0:c1 - b0] = True
    if (~inner).sum() < 8:
        return None
    unlike = (np.linalg.norm(lab - np.median(lab[~inner], axis=0), axis=2) > UNLIKE_LAB) & inner
    if unlike.sum() < 100:
        return None
    mask = np.zeros((h, w), bool)
    mask[a0:a1, b0:b1] = unlike
    return mask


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
                    mask = (box_unlike if name == 'rack' else box_filled if name in BOX_FILLED else box_mask)(self.images[cam], c['box'], c['area'])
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
        name = look_name(params['attempt'], params['t'])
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
    episodes = core.Episodes(StoreLocator)
    if os.path.exists(args.socket):
        os.unlink(args.socket)
    with Service(args.socket, segmenter, episodes, shared) as service:
        print(f'{core.PROTOCOL} (store) ready on {args.socket}', flush=True)
        service.serve_forever()


if __name__ == '__main__':
    main()
