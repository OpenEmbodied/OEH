"""General locate, service side: open-vocabulary segmentation of the images one request carries, as pixel summaries.

One process in the perception environment holds the model and answers the Unix-socket protocol of general/locate.py,
one request at a time. A request is a text and the RGB images of the selected cameras; the answer is, per camera, at
most TOP_K candidate regions as summaries (score, centre, bounding rectangle, area), best first. No mask leaves the
process, no geometry is done here, and nothing but images and a text comes in.

    CUDA_VISIBLE_DEVICES=<gpu> python -m oeh_policy.general.locate_service --socket S --segmenter sam3 --sam3-checkpoint C
    python -m oeh_policy.general.locate_service --socket S --segmenter fake      # wiring checks, no model
"""
from __future__ import annotations

import argparse
import math
import os
import socketserver
import stat
import threading
import time
from typing import Protocol

import numpy as np

from .locate import DEFAULT_SECONDS, PROTOCOL, check_request, receive, send, short, unpack

TOP_K = 5  # most candidates returned per camera (a count); a control-design choice
MIN_SCORE = 0.3  # segmenter score, 0..1, under which a candidate is dropped; a control-design choice, not tuned on real images


class Segmenter(Protocol):
    """What the service needs of a model: the regions of one image that a text names, best first."""

    def candidates(self, image: np.ndarray, text: str) -> list[tuple[np.ndarray, float]]:
        """``[(mask bool HxW, score float), ...]`` for a uint8 HxWx3 image, best first."""


def summarise(mask, score):
    """A mask as numbers: its score, its centroid [u, v], its inclusive pixel bounds [u0, v0, u1, v1] and its area."""
    rows, columns = np.nonzero(mask)
    if not rows.size:
        raise ValueError("an empty mask has no summary")
    return {"score": float(score), "center_px": [float(columns.mean()), float(rows.mean())],
            "box_px": [int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())], "area_px": int(rows.size)}


def measure(segmenter, images, text, deadline=None):
    """``{"views": {camera: [summary, ...]}}``: per image the TOP_K best candidates that score MIN_SCORE or more."""
    views = {}
    for camera, image in images.items():
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("the request ran out of time before every camera was segmented")
        kept = []
        for mask, score in segmenter.candidates(image, text):
            mask, score = np.asarray(mask), float(score)
            if mask.shape != image.shape[:2]:
                raise ValueError(f"the segmenter returned a mask of shape {mask.shape} for an image of {image.shape[:2]}")
            if math.isfinite(score) and score >= MIN_SCORE and mask.any():
                kept.append((mask, score))
        kept.sort(key=lambda item: -item[1])
        views[camera] = [summarise(mask, score) for mask, score in kept[:TOP_K]]
    return {"views": views}


class FakeSegmenter:
    """A stand-in for tests and wiring checks, with no model: it IGNORES THE TEXT.

    One candidate with score 1.0: the pixels whose brightest channel equals the image's maximum. An image of one
    uniform brightness has no candidate.
    """

    def candidates(self, image, text):
        brightest = np.asarray(image).max(axis=2)
        if brightest.max() == brightest.min():
            return []
        return [(brightest == brightest.max(), 1.0)]


def _array(value):
    """A numpy array of a model output that may be a torch tensor, without importing torch here."""
    return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


class Sam3Segmenter:
    """SAM3 through the perception environment's wrapper, loaded on first use (or by ``load``).

    The wrapper is imported inside ``load``, so this module imports on a machine that has neither it nor torch.
    """

    def __init__(self, checkpoint, device_index=0):
        self.checkpoint, self.device_index, self._sam = str(checkpoint), int(device_index), None

    def load(self):
        if self._sam is None:
            from pyrualean.hosts.sam3_local import shared  # only the perception environment has this package
            self._sam = shared(self.checkpoint, self.device_index)
        return self._sam

    def candidates(self, image, text):
        sam = self.load()
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
        state = sam._state_for(pixels)
        with sam._autocast():
            out = sam._processor.set_text_prompt(prompt=text, state=state)
        masks, scores = out.get("masks"), out.get("scores")
        if masks is None or scores is None:
            return []
        masks, scores = _array(masks), _array(scores).reshape(-1)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3 or masks.shape[0] != scores.size:
            raise ValueError(f"the model returned masks of shape {masks.shape} with {scores.size} scores")
        return [(masks[index] > 0, float(scores[index])) for index in np.argsort(-scores, kind="stable")]


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        service = self.server
        self.request.settimeout(service.seconds)
        try:
            header, payload = receive(self.request)
            answer = {"protocol": PROTOCOL, "result": service.answer(header, payload)}
        except Exception as exc:  # noqa: BLE001 - an answer, for this request only; the service goes on
            answer = {"protocol": PROTOCOL, "error": short(f"{type(exc).__name__}: {exc}")}
        try:
            send(self.request, answer)
        except (OSError, ValueError):
            pass  # the caller has left, or the answer cannot be sent; the next request is unaffected


class Service(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """The socket server: a thread per connection, the segmenter behind a lock, each request bounded by ``seconds``.

    The bound covers each socket operation, the wait for the lock, and the start of each camera's segmentation; a
    segmentation that has started is not interrupted.
    """
    daemon_threads = True

    def __init__(self, path, segmenter, seconds=DEFAULT_SECONDS):
        self.segmenter, self.seconds, self.one_at_a_time = segmenter, float(seconds), threading.Lock()
        super().__init__(path, _Handler)

    def answer(self, header, payload):
        text, cameras = check_request(header)
        images = unpack(payload, cameras)
        deadline = time.monotonic() + self.seconds
        if not self.one_at_a_time.acquire(timeout=self.seconds):
            raise TimeoutError("the service stayed busy with another request")
        try:
            return measure(self.segmenter, images, text, deadline)
        finally:
            self.one_at_a_time.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--segmenter", required=True, choices=("sam3", "fake"))
    parser.add_argument("--sam3-checkpoint")
    parser.add_argument("--device-index", type=int, default=0, help="index among the visible devices")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="time bound of one request")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or not math.isfinite(args.seconds):
        parser.error("--seconds is a positive number")
    if args.segmenter == "sam3":
        if not args.sam3_checkpoint:
            parser.error("--segmenter sam3 needs --sam3-checkpoint")
        segmenter = Sam3Segmenter(args.sam3_checkpoint, args.device_index)
        segmenter.load()  # before the socket exists: the ready line means ready, and no first caller pays for the load
    else:
        segmenter = FakeSegmenter()
    if os.path.lexists(args.socket):
        if not stat.S_ISSOCK(os.lstat(args.socket).st_mode):
            parser.error(f"{args.socket} exists and is not a socket")
        os.unlink(args.socket)  # left by an earlier service
    with Service(args.socket, segmenter, args.seconds) as service:
        print(f"{PROTOCOL} ready on {args.socket} ({args.segmenter})", flush=True)
        try:
            service.serve_forever()
        finally:
            if os.path.lexists(args.socket):
                os.unlink(args.socket)


if __name__ == "__main__":
    main()
