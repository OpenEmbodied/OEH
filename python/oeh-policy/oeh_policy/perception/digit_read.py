"""Which digit each number block shows, asked of the model from the head image with the detector's shapes lettered (arrange_largest_number,
round 8). The image, the letters and the prompt are the ones the scripted rounds 5-7 fed their programs with (node scratch
arrange-20261102: shapes_marked.py, gpt_near_r7.py): the head image twice enlarged, a red capital letter over every digit-shaped region
the locate reads, and the question below; the same model and reasoning effort. No truth, no history, no fit score goes with the question.
The arrange locate service calls it for the label ``digit values`` (a request with ``judge``), with the service's --read-accounts."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time

import cv2
import numpy as np

from . import digit_locate as dl
from . import pose_shape_fit as shape

MODEL, EFFORT = "gpt-6-astra", "xhigh"
PROMPT = ("This is the head camera image of a robot's table, enlarged 2x. Wooden number blocks (single digits 0-9) lie on the table among "
          "other objects. Red capital letters mark shapes a detector found; some marks are on number blocks, some are not. Under the image "
          "every lettered shape is shown again, much enlarged, in its own tile with its letter in the tile's corner: read the digit from "
          "its tile. For every letter that marks a number block, say which digit that block shows (read it as it lies; it may be turned). "
          "Reply with JSON only, like {\"A\": 5, \"C\": 2}, leaving out letters that are not on a number block.")
TILE_HALF_PX, TILE_UP, TILES_A_ROW = 22, 6, 4  # a tile: this many source pixels each way from the shape's middle, enlarged this many times
SECONDS = 85  # a call; three reads stay within the locate client's wait for a request with judge (300 s)
READS, AGREE = 3, 2  # the image is read up to READS times; a letter's digit needs AGREE reads
ACCOUNTS_DIR = "/root/codex-accounts"
MAX_SHAPES = 26
ZONE_X_M, ZONE_Y_M = 0.50, (-0.36, 0.03)  # the table where a digit can lie (layouts: x within 0.4, y -0.25 to -0.05; the pads; the hands' reach):
# a digit-coloured region outside it is another object. Round-8 precheck 4: 15 to 17 regions lettered on one image, about 110 s of fitting


def lettered(locator, image):
    """The digit-shaped regions the locate reads on the head image, left to right, and the image with a letter over each (BGR, 2x)."""
    view = locator.views["cam_head"]
    hide = shape.dark_robot(image)
    shapes = []
    if locator.reader.digit_model is not None:
        for region in shape.learned_regions(image, locator.reader.digit_model, hide, *dl.REGION_PX):
            rows, cols = np.nonzero(region)
            x, y = (float(v) for v in shape._on_table(view, rows, cols, locator._base_z(view, region) + 0.008).mean(axis=0))
            if not (abs(x) <= ZONE_X_M and ZONE_Y_M[0] <= y <= ZONE_Y_M[1]):
                continue  # not where a digit can lie: not fitted (a fit takes seconds) and not lettered (fewer letters for the read)
            fit = dl.fit_digit(view, region, ~hide, locator.reader.glyphs, base_z=locator._base_z(view, region), faces=(False, True))
            if fit is None or fit["iou"] < dl.FIT_LOW or not 0.5 < fit["ratio"] < 2.2:
                continue
            rows, cols = np.nonzero(region)
            shapes.append({"pos": [round(float(fit["x"]), 4), round(float(fit["y"]), 4)], "px": [int(cols.mean()), int(rows.mean())],
                           "h": int(rows.max() - rows.min() + 1)})
    shapes.sort(key=lambda s: s["px"][0])
    shapes = shapes[:MAX_SHAPES]
    mark = cv2.cvtColor(image, cv2.COLOR_RGB2BGR).copy()
    for k, s in enumerate(shapes):
        x, y = s["px"]
        cv2.putText(mark, chr(65 + k), (x - 6, max(12, y - s["h"] // 2 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    top = cv2.resize(mark, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return {chr(65 + k): s for k, s in enumerate(shapes)}, np.vstack([top, tiles(image, shapes, top.shape[1])]) if shapes else top


def tiles(image, shapes, width):
    """Every lettered shape once more, enlarged, in a tile of its own with its letter in the corner (BGR), TILES_A_ROW to a row. On the
    2x image a digit is about 40 pixels high: round 6 read a 3 as 5 there, round 8 a 3 as 5 twice running and 7s as 1s; a letter drawn
    between two shapes was taken for the neighbour's."""
    side = 2 * TILE_HALF_PX * TILE_UP
    gap = max(4, (width - TILES_A_ROW * side) // (TILES_A_ROW + 1))
    rows = (len(shapes) + TILES_A_ROW - 1) // TILES_A_ROW
    sheet = np.full((rows * (side + gap) + gap, width, 3), 255, np.uint8)
    padded = cv2.copyMakeBorder(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), TILE_HALF_PX, TILE_HALF_PX, TILE_HALF_PX, TILE_HALF_PX, cv2.BORDER_REPLICATE)
    for k, s in enumerate(shapes):
        x, y = s["px"]
        crop = padded[y:y + 2 * TILE_HALF_PX, x:x + 2 * TILE_HALF_PX]
        tile = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(tile, (0, 0), (side - 1, side - 1), (0, 0, 255), 2)
        cv2.rectangle(tile, (0, 0), (38, 38), (255, 255, 255), -1)
        cv2.putText(tile, chr(65 + k), (7, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
        r0, c0 = gap + (k // TILES_A_ROW) * (side + gap), gap + (k % TILES_A_ROW) * (side + gap)
        sheet[r0:r0 + side, c0:c0 + side] = tile
    return sheet


def ask(image_path, account, seconds=SECONDS):
    """One fresh read-only codex session on ``account``: {text, usage, wall_s, rc, err}."""
    argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-m", MODEL,
            "-c", f'model_reasoning_effort="{EFFORT}"', "-i", image_path, "--cd", "/tmp"]
    env = dict(os.environ, CODEX_HOME=f"{ACCOUNTS_DIR}/{account}")
    start = time.time()
    done = subprocess.run(argv + ["--", PROMPT], capture_output=True, text=True, env=env, timeout=seconds, stdin=subprocess.DEVNULL)
    usage, text = None, ""
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "turn.completed":
            usage = event.get("usage")
        item = event.get("item") or {}
        if item.get("type") == "agent_message":
            text = item.get("text") or text
    return dict(text=text, usage=usage, wall_s=round(time.time() - start, 1), rc=done.returncode, err=done.stderr[-300:] if done.returncode else "")


def parse(text, shapes):
    """The reply's {letter: digit} for letters that mark a shape; None when it holds no such JSON."""
    for chunk in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            reply = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(reply, dict):
            return {str(l): int(v) for l, v in reply.items() if str(l) in shapes and str(v).strip().isdigit() and 0 <= int(v) <= 9}
    return None


def read(shapes, image_path, accounts, table_z):
    """The reading for ``digit values``: items [{value, pos, letter}], and under ``judge`` what was asked and answered (account, usage,
    wall_s, error, image, replies, failed). The image is read up to READS times, each a fresh session, and a letter gets the digit at
    least AGREE reads give it; two reads that agree letter for letter need no third (round-8 precheck 4, one image with 15 to 17 letters
    read seven times: five right, once the 6 put under the neighbouring letter, once a digit given to a thing that is none; each wrong
    in its own way). With one read answered, that read stands. Logins in turn, each at most once a read; a failed call goes on to the
    next. Read-only: never refreshes a login."""
    judge = {"image": image_path, "shapes": len(shapes), "model": MODEL, "effort": EFFORT, "reply": None, "replies": [], "account": None,
             "usage": None, "wall_s": None, "error": None, "failed": [], "calls": 0}
    if not shapes:
        judge["error"] = "no digit shape to letter"
    elif not accounts:
        judge["error"] = "the service has no --read-accounts"
    started, rounds = time.time(), 0
    while judge["error"] is None and len(judge["replies"]) < READS and rounds < READS + 1:
        rounds += 1
        if len(judge["replies"]) == AGREE and all(r == judge["replies"][0] for r in judge["replies"]):
            break
        reply = None
        for account in accounts:
            judge["calls"] += 1
            try:
                answer = ask(image_path, account)
            except subprocess.TimeoutExpired:
                judge["failed"].append({"account": account, "error": "timeout"})
                continue
            reply = None if answer["rc"] else parse(answer["text"], shapes)
            if reply is None:
                judge["failed"].append({"account": account, "error": (answer["err"] or answer["text"])[-200:], "wall_s": answer["wall_s"]})
                continue
            judge["replies"].append(reply)
            judge["account"] = account
            usage = answer["usage"] or {}
            judge["usage"] = {k: (judge["usage"] or {}).get(k, 0) + v for k, v in usage.items() if isinstance(v, (int, float))} or judge["usage"]
            break
        if reply is None and not judge["replies"]:
            break  # no login answered the first read: nothing to wait for
    judge["wall_s"] = round(time.time() - started, 1)
    replies = judge["replies"]
    if not replies and judge["error"] is None:
        judge["error"] = "no login answered"
    final = None
    if len(replies) == 1:
        final = dict(replies[0])
    elif replies:
        final = {}
        for letter in shapes:
            votes = [r[letter] for r in replies if letter in r]
            best = max(set(votes), key=votes.count) if votes else None
            if best is not None and votes.count(best) >= AGREE:
                final[letter] = best
    judge["reply"] = final
    items = [{"value": value, "letter": letter, "pos": [shapes[letter]["pos"][0], shapes[letter]["pos"][1], table_z], "confidence": 1.0, "views": 1}
             for letter, value in sorted((final or {}).items())]
    note = judge["error"] or f"{len(items)} of {len(shapes)} lettered shapes read as digits ({len(replies)} read{'s' if len(replies) != 1 else ''})"
    return {"items": items, "confidence": 1.0 if final is not None else 0.0, "views": 1, "note": note, "judge": judge}
