"""Service Definition `scene.locate`: one object's observation between actions, read from the public observation alone.

Owns the service key, the wire literal of the locate socket service, the fields of a reading, the two methods a locator has and the
two a mask source has, and the classes every per-task locator service shares: `LiveMasks` (SAM3 over the images of one
observation), `ImagesOnly` (the images and no segmenter) and `sam3_candidates`. They used to live in `pose_provider`, the default
provider's module, which every `*_locate_service.py` had to import; `pose_provider` re-exports them, so the old import path
returns the same objects. The definition holds no locator: `rescue_locate.PerceptionClient` (through the Provider module
`perception.locate`) and the per-task locators implement it.

Locate runs as a socket service on the node (`oeh_policy.perception.locate_service`); skills reach it over RPC, not by import. The
protocol string and every byte on the wire are unchanged by this module.

A Provider is the function form of docs/plugin-protocol.md R1.8: a module exporting `enabled(cfg)`, `validate_config(cfg)` and every
name of PROVIDER_API. This module imports nothing of the package at load (numpy and the standard library; `unpack` reads contracts.CAMERAS lazily).

Since D2 it also owns what every per-task locate service shares and used to import from `locate_service` and `review_locate`: the
socket frame (`send`, `receive`, `unpack`, one length-prefixed JSON header plus an npz payload), the request check
(`validate_request`), `plain` and `Episodes` (one locator per attempt). Those two modules re-export them under their old names,
so every old import path returns the same objects and the bytes on the wire are unchanged.

Since D4 it also holds the mask source of the services that ask a SAM3 served elsewhere: `SharedSam3` with what it calls
(`box_mask`, `whole_box`, `png_request`, `_ask`, `BORDER_PX`, `UNLIKE_LAB`), the code of `toast_locate_service`'s copied
unchanged except that OpenCV is imported where it is used (so loading this module, or a Provider, still needs no OpenCV); and
`look_name`, the saved frame's name, moved from `block_locate_service`, which re-exports it. The garment service (D4) and the
block service (D5) take both from here instead of importing other tasks' services. The store service (D6) takes `box_mask`,
`png_request`, `_ask`, the two constants and `look_name` from here but keeps its own `SharedSam3`, which picks the mask by label. The
fasten service (D7) asks no SAM3; it still reaches this module's protocol, request check, `Episodes`, `plain`, `SECONDS`, `ImagesOnly`
and frame through `locate_service` and `review_locate`, left byte-unchanged while an open fasten branch adds that file. The digit readout
(D8) has no service of its own: the arrange service serves it. The arrange service (D10) takes the protocol, request check, `Episodes`,
`plain`, `SECONDS`, frame, `png_request`, `_ask` and the two constants from here and keeps its own `SharedSam3` (head camera only, its
frame written when built) and `box_mask` (the box taken as given, not cast to integers). The hang service (D9) takes the protocol,
request check, `Episodes`, `plain`, `SECONDS`, frame, `box_mask`, `png_request`, `_ask` and the two constants from here and keeps its
own `SharedSam3` (no bread fallback). `toast_locate_service` keeps its own copy for now (an open task line edits
that file): until the toast D-PR switches it to this one, a test pins the two copies to the same code. These are the services'
own helpers, not part of PROVIDER_API: no Provider exports them.
"""
import base64
import hashlib
import io
import json
import os
import socket
import struct

import numpy as np

SERVICE = "scene.locate"

# The wire literal of locate_service: `locate_service.PROTOCOL` is this string.
PROTOCOL = "oeh.perception-locate.v1"
# A reading: {pos: [x, y, z], yaw: [{deg, score}, {deg, score}] best first, confidence, views, note}; None when nothing is seen.
READING_FIELDS = ("pos", "yaw", "confidence", "views", "note")
# A locator provider (what api.locate talks to): begin(label, cameras, near, crops, frame) -> rows to hold still;
# finish(frame) -> (reading, record).
LOCATOR_METHODS = ("begin", "finish")
# A mask source (what a locator's observe() reads): masks(name, cam) -> [(mask, score)] best first; image(cam) -> RGB array.
MASK_SOURCE_METHODS = ("masks", "image")

SECONDS = 60
EXCLUDE_MAX = 8  # pack (2026-11-02): places already read as other objects; a mask centred within EXCLUDE_M of one is not this label's
PAD_LABEL, PAD_SURE = 'target_t', 0.5  # the pad's first reading at or above this is kept (standard g1's t=0 read 0.72 at 0.1 mm); the skill's own line
MAX_HEADER, MAX_PAYLOAD = 64 * 1024, 64 * 1024 * 1024


def send(connection, header, payload=b''):
    """One frame: >II (header bytes, payload bytes), the JSON header, the payload."""
    raw = json.dumps(header, allow_nan=False).encode()
    connection.sendall(struct.pack('>II', len(raw), len(payload)) + raw + payload)


def exact(connection, size):
    chunks = []
    while size:
        chunk = connection.recv(min(size, 1 << 20))
        if not chunk:
            raise ConnectionError('the peer closed the socket')
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def receive(connection):
    head, body = struct.unpack('>II', exact(connection, 8))
    if head > MAX_HEADER or body > MAX_PAYLOAD:
        raise ValueError('locate message exceeds its bound')
    return json.loads(exact(connection, head)), exact(connection, body)


def unpack(payload):
    """The public observation a frame carries: the three cameras' colour and the pinned EEF state."""
    from ..contracts import CAMERAS, STATE
    with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
        return {'vision': {camera: {'color': arrays[f'vision_{camera}']} for camera in CAMERAS},
                'state': {key: arrays[f'state_{key}'] for key in STATE}}


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def validate_request(params):
    """The locate call as the worker made it, plus which attempt and which row it is at."""
    if not isinstance(params, dict) or set(params) - {'exclude', 'judge'} != {'attempt', 't', 'label', 'cameras', 'near', 'crops'}:
        raise ValueError('a perception locate request takes attempt, t, label, cameras, near and crops (and optionally exclude, judge)')
    if 'judge' in params and params['judge'] is not True:
        raise ValueError("locate's judge is true or left out")
    exclude = params.get('exclude')
    if 'exclude' in params and not (isinstance(exclude, list) and 1 <= len(exclude) <= EXCLUDE_MAX and all(
            isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) for v in p) for p in exclude)):
        raise ValueError(f"locate's exclude is a list of 1..{EXCLUDE_MAX} [x, y] places already taken by other objects")
    if not isinstance(params['attempt'], str) or not params['attempt'] or type(params['t']) is not int:
        raise ValueError('attempt is a string, t an integer')
    if not isinstance(params['label'], str) or params['crops'] is not False:
        raise ValueError('label is a string; the service returns no crops')
    cameras, near = params['cameras'], params['near']
    if cameras is not None and not (isinstance(cameras, list) and all(isinstance(c, str) for c in cameras)):
        raise ValueError("locate's cameras are a list of names")
    if near is not None and not (isinstance(near, list) and len(near) == 3 and all(type(v) in (int, float) for v in near)):
        raise ValueError("locate's near is [x, y, z]")
    return params


class Episodes:
    """One ``Locator`` per attempt, built on its first request; the oldest dropped past a handful."""

    def __init__(self, make_locator, keep=8):
        self.make_locator, self.keep, self.locators, self.order, self.pads = make_locator, keep, {}, [], {}

    def pad(self, attempt, label, reading, detail, t):
        """The pad does not move (push_T): the attempt's first sure reading of it stands for every later one. A hand or the
        block covers it later, and a part of it then fits worse than the whole did (L3G-r1 replays). ``detail['pad_from']``."""
        if label != PAD_LABEL:
            return reading
        kept = self.pads.get(attempt)
        if kept is None:
            if reading is not None and reading.get('confidence', 0.0) >= PAD_SURE:
                self.pads[attempt] = kept = dict(reading, note=f'first sure reading at t={t}; the pad does not move')
                detail['pad_from'] = 'this reading'
            return reading
        detail['pad_from'] = 'kept'
        return kept

    def of(self, attempt):
        if attempt not in self.locators:
            self.locators[attempt] = self.make_locator()
            self.order.append(attempt)
            while len(self.order) > self.keep:
                gone = self.order.pop(0)
                self.locators.pop(gone, None)
                self.pads.pop(gone, None)
        return self.locators[attempt]


class LiveMasks:
    """SAM3 (pyrualean's LocalSam3) over the images of one observation; the top candidates of each prompt of a label."""

    def __init__(self, sam3, images, prompts, top=4, min_score=0.05):
        self.sam3, self.images, self.prompts, self.top, self.min_score, self.cache = sam3, images, prompts, top, min_score, {}

    def masks(self, name, cam):
        key = (name, cam)
        if key not in self.cache:
            found = []
            for prompt in self.prompts[name]:
                found += sam3_candidates(self.sam3, self.images[cam], prompt, self.top, self.min_score)
            self.cache[key] = sorted(found, key=lambda x: -x[1])
        return self.cache[key]

    def image(self, cam):
        return self.images[cam]


def sam3_candidates(sam, image, prompt, top=4, min_score=0.05):
    """[(mask, score)] of one prompt, best first (LocalSam3.segment keeps only the best)."""
    pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
    state = sam._state_for(pixels)
    with sam._autocast():
        out = sam._processor.set_text_prompt(prompt=prompt, state=state)
    masks, scores = out.get("masks"), out.get("scores")
    if masks is None or scores is None:
        return []
    masks = masks.detach().float().cpu().numpy() if not isinstance(masks, np.ndarray) else masks
    scores = (scores.detach().float().cpu().numpy() if not isinstance(scores, np.ndarray) else scores).reshape(-1)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    return [(masks[i] > 0, float(scores[i])) for i in np.argsort(-scores)[:top] if scores[i] >= min_score and (masks[i] > 0).any()]


class ImagesOnly:
    """A source with the images and no segmenter: the first look (SAM3) cannot happen, colour reads still can."""

    def __init__(self, images):
        self.images = images

    def image(self, cam):
        return self.images[cam]

    def masks(self, name, cam):
        return []


# D4: a SAM3 served elsewhere (the H100's, sam3_serve's protocol: the PNG's bytes in as ``png_b64``, each prompt's candidates out
# as box, area and score, no mask); each candidate's mask is rebuilt inside its box from colour. toast_locate_service's code, copied:
# keep the two the same until the toast D-PR deletes that copy (test_the_definitions_sam3_copy_is_the_toast_services_code).
BORDER_PX = 3
UNLIKE_LAB = 12.0  # a pixel this far (Lab) from the border's median is the object's


def box_mask(image, box, area):
    """A candidate's mask from its box alone: unlike the border around it, the largest piece; None when that is not about SAM3's area."""
    import cv2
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
        conn.settimeout(SECONDS)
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
        import cv2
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


def look_name(attempt, t):
    """The saved frame's name: the attempt's tail, a hash of the whole attempt, and the step. SharedSam3 writes a frame only when its file is
    missing, so a name without the step sends every later read of an attempt the attempt's first frame: the earlier name, the attempt and
    step cut to 120 characters, lost the step on the campaign attempts' long paths (stack round 7 hold-out random g1 l22: all four reads after
    step 116 were answered from the step-0 frame, one block short where OpenWAM had moved it). Moved from block_locate_service (D4)."""
    clean = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(attempt))
    return f"{clean[-80:]}_{hashlib.sha1(str(attempt).encode()).hexdigest()[:8]}_{t}"


# Locked key set: what a Provider of this service exports.
VOCABULARY = ("SERVICE", "PROTOCOL", "READING_FIELDS", "LOCATOR_METHODS", "MASK_SOURCE_METHODS")
SHARED = ("LiveMasks", "ImagesOnly", "sam3_candidates", "Episodes", "plain", "validate_request", "send", "receive", "unpack")
PROVIDER_API = VOCABULARY + SHARED + ("make",)
# A per-task Provider (rows `perception.locate.<task>`) adds: TASK (the task's name), locator() (the locator class, imported lazily)
# and service_module (the dotted name of its socket service, `python -m` it). A readout row (D8, `perception.locate.digit`) names
# the service that answers its label (the arrange service), and its locator() is the reader that service's locator holds.
TASK_API = ("TASK", "locator", "service_module")
GENERIC_ROW = "perception.locate"  # the row whose flat block (review.rescue_skills.locate) holds the socket a per-task row serves at
LIFECYCLE = ("enabled", "validate_config")


def check_provider(module):
    """Refuse a Provider module that lacks part of the locked API (before start, not at the first call)."""
    name = getattr(module, "__name__", module)
    missing = [key for key in LIFECYCLE + PROVIDER_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{name} does not provide {SERVICE}: missing {missing}")
    if tuple(getattr(module, key) for key in VOCABULARY) != tuple(globals()[key] for key in VOCABULARY):
        raise ValueError(f"{name} disagrees with {SERVICE} on its vocabulary")
    if any(getattr(module, key) is not globals()[key] for key in SHARED):
        raise ValueError(f"{name} disagrees with {SERVICE} on the shared classes")
    return module


def check_locator(provider):
    """Refuse a locator provider without begin and finish (what `make` returns)."""
    missing = [m for m in LOCATOR_METHODS if not callable(getattr(provider, m, None))]
    if missing:
        raise ValueError(f"{type(provider).__name__} is not a {SERVICE} locator: missing {missing}")
    return provider


def check_task_provider(module):
    """A per-task Provider: the whole locked API of the definition, and the task's locator and service names."""
    check_provider(module)
    name = getattr(module, "__name__", module)
    missing = [key for key in TASK_API if not hasattr(module, key)]
    if missing:
        raise ValueError(f"{name} does not provide a per-task {SERVICE}: missing {missing}")
    if not isinstance(module.TASK, str) or not module.TASK or not callable(module.locator):
        raise ValueError(f"{name}: TASK is the task's name and locator() returns the locator class")
    return module


def task_row_enabled(cfg, row) -> bool:
    """A per-task row's switch (D3, shared by every `perception.locate.<task>` row): `plugins.composed` names it (a `disabled`
    row is not composed)."""
    spec = cfg.get("plugins")
    return isinstance(spec, dict) and row in spec.get("composed", ())


def check_task_row(cfg, row):
    """A per-task row's validator: no config of its own (the socket is the flat `review.rescue_skills.locate` block of the row
    `perception.locate`), and that row composed with it. Absent or `disabled`: nothing to check."""
    spec = cfg.get("plugins")
    rows = [r for r in (spec.get("rows", []) if isinstance(spec, dict) else []) if isinstance(r, dict) and r.get("id") == row]
    if not rows or rows[-1].get("disabled"):
        return
    if rows[-1].get("config") not in (None, {}):
        raise ValueError(f"plugin {row} takes no config: the socket is the config of plugin {GENERIC_ROW}")
    if GENERIC_ROW not in spec.get("composed", ()):
        raise ValueError(f"plugin {row} needs plugin {GENERIC_ROW}: its socket is that row's config")
