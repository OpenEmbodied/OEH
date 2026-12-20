"""Which way round an item lies, asked of Codex from crops with two opposite arrows (perception README, round 2, part 3b "方案 b").
The prompt, the crops and the arrow order are the frozen ones of experiments/review-ladder/perception/node/r2_codex.py; the question
carries no truth, history or template score. Held30, the item on the table: car 80%, toothbrush 100%, hammer 90%, shoe 97%, where the
template's own scores were right 34-68%. The locate service calls it for a request with ``judge`` (pack, 2026-11-02)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time

import cv2
import numpy as np

from . import pose_geometry as geo

MODEL = "gpt-6-astra"
ENDS = {"car": "the front of the car (its nose: hood and headlights, not the trunk or tail)",
        "electric_toothbrush": "the brush head of the electric toothbrush (the thin end with bristles, not the base of the handle)",
        "hammer": "the head of the hammer (the heavy metal or rubber striking end, not the end of the handle)",
        "shoe": "the toe of the shoe (not the heel or the ankle opening)"}
RULE_POINTS_AT_END = {"car": False, "electric_toothbrush": False, "hammer": False, "shoe": False}  # every rule axis points away from the working end
PROMPT = ("The image shows one object on a table from a robot's camera, once or twice. Each row: on the left the plain crop, on the right the same crop "
          "with two arrows, A and B, in opposite directions from the object's centre. Look only at the object at the arrows' origin. Which arrow points toward {end}? "
          "Look at the object itself. Reply with JSON only: {{\"arrow\": \"A\" or \"B\", \"confidence\": a number from 0 to 1}}.")
OVERRIDES = ['model_reasoning_effort="low"', "analytics.enabled=false", "include_permissions_instructions=false", "include_environment_context=false",
             "include_apps_instructions=false", "skills.include_instructions=false", "skills.bundled.enabled=false", 'web_search="disabled"', "tools.view_image=false"]
CROPS = (("cam_head", 55, 4), ("cam_left_wrist", 110, 2), ("cam_right_wrist", 110, 2))
SECONDS = 120
ACCOUNTS_DIR = "/root/codex-accounts"


def tile(image, view, pos, heading, a_first, half, up):
    r, c, d = view.project(np.asarray(pos, dtype=float)[None])
    if d[0] <= 0.03:
        return None
    row, col = float(r[0]), float(c[0])
    if not (-20 <= row < geo.SHAPE[0] + 20 and -20 <= col < geo.SHAPE[1] + 20):
        return None
    pad = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    r0, c0 = int(row), int(col)
    crop = pad[r0: r0 + 2 * half, c0: c0 + 2 * half]
    plain = cv2.resize(crop, (2 * half * up, 2 * half * up), interpolation=cv2.INTER_CUBIC)
    marked = plain.copy()
    centre = np.array([(col - c0 + half) * up, (row - r0 + half) * up])
    h = np.radians(heading)
    axis = np.array([np.cos(h), np.sin(h), 0.0])
    tips = []
    for sign in (1.0, -1.0):
        rr, cc, _ = view.project((np.asarray(pos, dtype=float) + sign * 0.05 * axis)[None])
        step = np.array([float(cc[0]) - col, float(rr[0]) - row])
        step = step / max(1e-6, np.linalg.norm(step)) * half * up * 0.75
        tips.append(centre + step)
    names = [("A", (0, 165, 255)), ("B", (255, 255, 0))] if a_first else [("B", (255, 255, 0)), ("A", (0, 165, 255))]
    for tip, (name, colour) in zip(tips, names):
        cv2.arrowedLine(marked, tuple(int(v) for v in centre), tuple(int(v) for v in tip), colour, 2, tipLength=0.15)
        cv2.putText(marked, name, (int(tip[0]) - 6, int(tip[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return np.hstack([plain, marked])


def compose(images_bgr, views, tag, label, pos, heading):
    """The question's image (BGR) and which arrow lies along +heading; None when no camera shows the place."""
    a_first = int(hashlib.sha256(f"{tag}|{label}".encode()).hexdigest(), 16) % 2 == 0
    rows = []
    for cam, half, up in CROPS:
        if cam in images_bgr and cam in views:
            part = tile(images_bgr[cam], views[cam], pos, heading, a_first, half, up)
            if part is not None:
                rows.append(part)
    if not rows:
        return None, a_first
    return np.vstack([cv2.copyMakeBorder(x, 0, 0, 0, 880 - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) if x.shape[1] < 880 else x for x in rows]), a_first


def ask(image_path, label, account, seconds=SECONDS):
    argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-m", MODEL, "-i", image_path, "--cd", "/tmp"]
    for value in OVERRIDES:
        argv += ["-c", value]
    env = dict(os.environ, CODEX_HOME=f"{ACCOUNTS_DIR}/{account}")
    start = time.time()
    done = subprocess.run(argv + ["--", PROMPT.format(end=ENDS[label])], capture_output=True, text=True, env=env, timeout=seconds, stdin=subprocess.DEVNULL)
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


def judge(images_rgb, state, tag, label, pos, heading, accounts, keep_dir=None):
    """{rule_heading, arrow, confidence, account, usage, wall_s, error}: the rule-axis heading Codex's answer means, None when it gave none.
    Logins in turn; a failed call (rc, no arrow) goes on to the next, each at most once. Read-only: never refreshes a login."""
    if label not in ENDS:
        return {"rule_heading": None, "error": f"no working end known for {label}"}
    views = geo.views_of({k: np.asarray(v, dtype=float) for k, v in state.items()})
    images = {cam: cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR) for cam, img in images_rgb.items()}
    composed, a_first = compose(images, views, tag, label, pos, heading)
    if composed is None:
        return {"rule_heading": None, "error": "no camera shows the place"}
    folder = keep_dir or tempfile.mkdtemp(prefix="front-judge-")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{re.sub(r'[^A-Za-z0-9_.-]', '_', tag)}__{label}.jpg")
    cv2.imwrite(path, composed, [cv2.IMWRITE_JPEG_QUALITY, 90])
    tried = []
    for account in accounts:
        try:
            reply = ask(path, label, account)
        except subprocess.TimeoutExpired:
            tried.append({"account": account, "error": "timeout"})
            continue
        match = re.search(r'"arrow"\s*:\s*"([AB])"', reply["text"])
        if reply["rc"] or not match:
            tried.append({"account": account, "error": (reply["err"] or reply["text"])[-200:]})
            continue
        arrow = match.group(1)
        says = heading if (arrow == "A") == a_first else heading + 180.0  # arrow A lies along +heading when a_first
        conf = re.search(r'"confidence"\s*:\s*([0-9.]+)', reply["text"])
        return {"rule_heading": round(geo.wrap(says if RULE_POINTS_AT_END[label] else says + 180.0), 2), "arrow": arrow, "a_first": a_first,
                "confidence": float(conf.group(1)) if conf else None, "account": account, "usage": reply["usage"], "wall_s": reply["wall_s"],
                "image": path, "failed": tried}
    return {"rule_heading": None, "error": "no login answered", "failed": tried, "image": path}
