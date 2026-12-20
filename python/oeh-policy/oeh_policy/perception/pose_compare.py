"""Offline comparison of the perception pose provider with the simulator's truth of the same frames. Development only: this is the
one file of the provider that reads truth, and only from recorded frames (experiments/review-ladder/perception/node).

    python -m oeh_policy.perception.pose_compare run <work> <tag>...     # estimates -> <work>/est/<tag>.jsonl
    python -m oeh_policy.perception.pose_compare table <work> [--out f]  # the error tables of H-P1/H-P2/H-P3
    python -m oeh_policy.perception.pose_compare rules <work> <tag>...   # the recomputed rules on truth poses vs the probe's judgement
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import sys
import time

import numpy as np

from . import pose_geometry as geo
from .pose_library import Library
from .pose_provider import (PerceptionPoseProvider, StoredMasks, back_to_origin, pack_rules, push_t_errors, rule_heading, robot_unknown)

LABELS = {"pack": ["box", "car", "electric_toothbrush", "hammer", "shoe"], "push_T": ["t", "target_t"], "stack": ["bowl0", "bowl1", "bowl2"]}
PACK = ("car", "electric_toothbrush", "hammer", "shoe")
GRIPPED_M, MOVED_M = 0.09, 0.005


def task_of(tag):
    return "pack" if "pack_objects" in tag else "push_T" if "push_T" in tag else "stack"


def asset_of(instance):
    """'car_3_1' -> 'car_3' (the probe's instance name: class, asset index, spawn number)."""
    return instance.rsplit("_", 1)[0]


def frames_of(work, tag):
    return [json.loads(line) for line in open(f"{work}/frames/{tag}/frames.jsonl")]


# ---------------------------------------------------------------------------------------------- recomputed rules on truth poses

def rules_from_truth(truth, instances, library, label):
    box = truth["objects"]["box"]
    e = truth["objects"][label]
    return pack_rules(label, np.array(e["pos"]), geo.quat_matrix(e["quat"]), library.items[asset_of(instances[label])],
                      np.array(box["pos"]), geo.quat_matrix(box["quat"]), library.items[asset_of(instances["box"])])


def command_rules_check(work, tags):
    library = Library(f"{work}/assets")
    totals = {}
    for tag in tags:
        result = json.load(open(f"{work}/frames/{tag}/result.json"))
        instances = result["probe"]["objects"]
        rows = frames_of(work, tag)
        task = task_of(tag)
        origin = {arm: np.array(rows[0]["truth"]["arms"][arm]["pos"] + rows[0]["truth"]["arms"][arm]["quat"]) for arm in ("left", "right")}
        for row in rows:
            truth = row["truth"]
            if task == "pack":
                for label in PACK:
                    r = rules_from_truth(truth, instances, library, label)
                    probe = truth["objects"][label]
                    names = list(probe["checks"])
                    mine = [r["in_box"], r["box_rel"], r["world_facing"], r["box_up"]]
                    ok = [bool(m) == bool(probe["checks"][n]) for m, n in zip(mine, names)]
                    for name, good in zip(("in_box", "box_rel", "world_facing", "box_up"), ok):
                        t = totals.setdefault(name, [0, 0]); t[0] += good; t[1] += 1
                    t = totals.setdefault("qualifies", [0, 0]); t[0] += all(mine) == bool(probe["qualifies"]); t[1] += 1
            elif task == "push_T":
                t_, m = truth["objects"]["t"], truth["objects"]["target_t"]
                e = push_t_errors(t_["pos"], geo.quat_matrix(t_["quat"]), m["pos"], geo.quat_matrix(m["quat"]))
                mine = [e["angle_deg"] < 7.0, e["xy_m"] < 0.007, back_to_origin(truth["arms"], origin)]
                for name, a, b in zip(("qpos_close", "xy", "back_to_origin"), mine, truth["success_checks"]):
                    t = totals.setdefault(name, [0, 0]); t[0] += a == bool(b); t[1] += 1
    print(json.dumps(totals))
    return totals


# ---------------------------------------------------------------------------------------------- run the provider on one episode

def place_on_mat(provider):
    """The boundary set teleports the T onto the mat at each frame, leaving a ghost of it where it started (the renderer's, seen in no
    episode). A tracker that has pushed a T there would know it is near the mat: its last pose is the mat's, nothing from the truth."""
    t, mat = provider.tracks.get("t"), provider.tracks.get("target_t")
    if t is None or mat is None:
        return
    attitude = next(iter(t.item.places.values()))
    x = np.array([1.0, 0.0, 0.0])
    t.rot = geo.rz(geo.heading(mat.rot @ x) - geo.heading(attitude @ x)) @ attitude
    t.pos = np.array([mat.pos[0], mat.pos[1], t.item.rest_z(t.rot)])
    t.lost, t.flip_votes = 0, 0


def command_run(work, tags, single_frame=False, est_dir="est"):
    library = Library(f"{work}/assets")
    os.makedirs(f"{work}/{est_dir}", exist_ok=True)
    for tag in tags:
        meta = json.load(open(f"{work}/masks/{tag}.json"))
        arrays = np.load(f"{work}/masks/{tag}.npz")
        task = task_of(tag)
        provider = PerceptionPoseProvider(LABELS[task], library)
        by_t = {row["t"]: row for row in frames_of(work, tag)}
        t0 = time.time()
        with open(f"{work}/{est_dir}/{tag}.jsonl", "w") as out:
            for t in meta["frames"]:
                row = by_t[t]
                start = time.time()
                if tag.startswith("sweep") and t > 0:
                    place_on_mat(provider)
                estimate = provider.step(t, row["state"], StoredMasks(meta, arrays, t, f"{work}/frames/{tag}"))
                out.write(json.dumps({"t": t, "est": estimate, "wall_s": round(time.time() - start, 3)}) + "\n")
                out.flush()
                if single_frame:
                    provider.tracks = {}
        print(tag, "frames", len(meta["frames"]), "wall", round(time.time() - t0), flush=True)


# ---------------------------------------------------------------------------------------------- errors of one frame

def yaw_of_quat(quat):
    r = geo.quat_matrix(quat)
    return geo.heading(r @ np.array([1.0, 0.0, 0.0]))


def tilt_of_quat(quat):
    return math.degrees(math.acos(float(np.clip(geo.quat_matrix(quat)[2, 2], -1.0, 1.0))))


def judgement_frames(rows):
    """Every 40 rows from t=0, plus the frames around a flip of any object's qualifies or any push_T condition: chosen from the
    truth and row numbers only, before any estimate, at most 20 flip frames per episode."""
    chosen = {row["t"] for row in rows if row["t"] % 40 == 0}
    flips = []
    previous = None
    for i, row in enumerate(rows):
        now = ([bool(e.get("qualifies")) for e in row["truth"]["objects"].values() if "qualifies" in e], [bool(x) for x in row["truth"].get("success_checks") or []])
        if previous is not None and now != previous:
            flips.append(i)
        previous = now
    picked = flips if len(flips) <= 20 else [flips[int(k * len(flips) / 20)] for k in range(20)]
    for i in picked:
        chosen.add(rows[max(0, i - 1)]["t"])
        chosen.add(rows[i]["t"])
    return chosen


def bowl_assignment(first_row, estimate):
    """Bowls are one instance and the rules treat them alike: labels are matched to truth once, at the first frame."""
    names = [k for k in ("bowl0", "bowl1", "bowl2")]
    best, cost = None, 1e9
    for perm in itertools.permutations(names):
        c = 0.0
        for mine, theirs in zip(names, perm):
            e = estimate["objects"].get(mine) or {}
            if e.get("pos") is None:
                c += 1.0
            else:
                c += float(np.linalg.norm(np.array(e["pos"]) - np.array(first_row["truth"]["objects"][theirs]["pos"])))
        if c < cost:
            best, cost = dict(zip(names, perm)), c
    return best


def bucket_of(label, truth_entry, truth, instances, rest, rows_state):
    tcp = [geo.tool_center(np.array(truth["arms"][arm]["pos"] + truth["arms"][arm]["quat"])) for arm in ("left", "right")]
    pos = np.array(truth_entry["pos"])
    d = min(float(np.linalg.norm(pos - p)) for p in tcp)
    closed = [float(np.ravel(rows_state[f"{arm}_ee_joint_state"])[0]) <= 0.75 for arm in ("left", "right")]
    grasp = any(c and float(np.linalg.norm(pos - p)) < GRIPPED_M for c, p in zip(closed, tcp))
    if grasp:
        return "held"
    if "checks" in truth_entry and list(truth_entry["checks"].values())[0]:
        return "in_box"
    if rest is not None and float(np.linalg.norm(pos - np.array(rest))) < MOVED_M:
        return "rest"
    return "moved"


def occlusion_of(view, unknown, item, truth_entry):
    rot, pos = geo.quat_matrix(truth_entry["quat"]), np.array(truth_entry["pos"])
    bounds = geo.mesh_bounds(view, item.vertices, rot, pos)
    if bounds is None:
        return 1.0
    crop = geo.Crop(*bounds)
    sil = geo.silhouette(view, item.vertices, item.faces, rot, pos, crop)
    if not sil.any():
        return 1.0
    return float((sil & unknown[crop.r0:crop.r1, crop.c0:crop.c1]).sum() / sil.sum())


def episode_rows(work, tag, library, est_dir="est"):
    """Per judgement frame and object: the estimate against the truth."""
    rows = frames_of(work, tag)
    instances = json.load(open(f"{work}/frames/{tag}/result.json"))["probe"]["objects"]
    estimates = {}
    for line in open(f"{work}/{est_dir}/{tag}.jsonl"):
        record = json.loads(line)
        estimates[record["t"]] = record["est"]
    task = task_of(tag)
    chosen = {row["t"] for row in rows} if tag.startswith("sweep") else judgement_frames(rows)
    origin = {arm: np.array(rows[0]["truth"]["arms"][arm]["pos"] + rows[0]["truth"]["arms"][arm]["quat"]) for arm in ("left", "right")}
    rest = {label: e["pos"] for label, e in rows[0]["truth"]["objects"].items() if "pos" in e}
    bowl_map = bowl_assignment(rows[0], estimates[rows[0]["t"]]) if task == "stack" else None
    out = []
    for row in rows:
        t = row["t"]
        if t not in chosen or t not in estimates:
            continue
        est = estimates[t]
        views = geo.views_of({k: np.asarray(v, dtype=float) for k, v in row["state"].items()})
        robot = robot_unknown({"cam_head": views["cam_head"]}, {k: np.asarray(v, dtype=float) for k, v in row["state"].items()})
        truth = row["truth"]
        for label in LABELS[task]:
            truth_label = bowl_map[label] if bowl_map else label
            te = truth["objects"][truth_label]
            ee = est["objects"].get(label) or {}
            item = library.items[asset_of(instances[truth_label])]
            record = {"tag": tag, "task": task, "t": t, "label": label, "bucket": bucket_of(truth_label, te, truth, instances, rest.get(truth_label), row["state"]),
                      "occluded": round(occlusion_of(views["cam_head"], robot["cam_head"], item, te), 3), "source": ee.get("source", "none"),
                      "confidence": ee.get("confidence", 0.0), "iou": ee.get("iou"), "views": ee.get("views"), "instance_ok": (ee.get("instance") == item.name),
                      "tilt_true": round(tilt_of_quat(te["quat"]), 1), "ambiguous": ee.get("ambiguous"), "age_rows": ee.get("age_rows")}
            if ee.get("pos") is None:
                record.update(pos_err=None, xy_err=None, yaw_err=None)
            else:
                dp = np.array(ee["pos"]) - np.array(te["pos"])
                record.update(pos_err=round(float(np.linalg.norm(dp)), 5), xy_err=round(float(np.linalg.norm(dp[:2])), 5))
                if label in PACK:
                    mine = rule_heading(geo.quat_matrix(ee["quat"]), library.items[ee["instance"]], label)
                    theirs = rule_heading(geo.quat_matrix(te["quat"]), item, label)
                    record["yaw_err"] = round(abs(geo.wrap(mine - theirs)), 2)
                elif label in ("t", "target_t"):
                    record["yaw_err"] = round(abs(geo.wrap(yaw_of_quat(ee["quat"]) - yaw_of_quat(te["quat"]))), 2)
                elif label == "box":
                    a = abs(geo.wrap(yaw_of_quat(ee["quat"]) - yaw_of_quat(te["quat"])))
                    record["yaw_err"] = round(min(a, 180.0 - a), 2)
                    record["box_tilt_err"] = round(abs(tilt_of_quat(ee["quat"]) - tilt_of_quat(te["quat"])), 2)
            if label in PACK and ee.get("pos") is not None:
                checks_true = te["checks"]
                names = list(checks_true)
                truth_vals = [bool(checks_true[n]) for n in names]
                mine_checks = ee.get("checks") or {}
                record.update(q_true=bool(te["qualifies"]), q_est=bool(ee.get("qualifies")), wf_true=truth_vals[2], wf_est=bool(mine_checks.get("world_facing")),
                              rules_true=truth_vals, rules_est=[bool(mine_checks.get(k)) for k in ("in_box", "box_rel", "world_facing", "box_up")])
            out.append(record)
        if task == "push_T":
            mine = est.get("success_checks") or [False, False, False]
            te, tm = truth["objects"]["t"], truth["objects"]["target_t"]
            margins = push_t_errors(te["pos"], geo.quat_matrix(te["quat"]), tm["pos"], geo.quat_matrix(tm["quat"]))
            out.append({"tag": tag, "task": task, "t": t, "label": "__checks__", "checks_true": [bool(x) for x in truth["success_checks"]], "checks_est": [bool(x) for x in mine],
                        "xy_true": margins["xy_m"], "angle_true": margins["angle_deg"]})
    return out


# ---------------------------------------------------------------------------------------------- tables

def stats(values):
    """Median and p90 with no-estimate frames counted as infinitely wrong."""
    a = np.array([np.inf if v is None else float(v) for v in values], dtype=float)
    if not len(a):
        return None, None, 0
    return float(np.percentile(a, 50, method="higher")), float(np.percentile(a, 90, method="higher")), len(a)


def fmt(x, scale=1.0, digits=1):
    return "—" if x is None else "∞" if not np.isfinite(x) else f"{x * scale:.{digits}f}"


def build_table(records):
    out = {"position": [], "heading": [], "buckets": [], "sources": []}
    keys = sorted({(r["task"], r["label"]) for r in records if r["label"] != "__checks__"})
    for task, label in keys:
        rs = [r for r in records if r["task"] == task and r["label"] == label]
        med, p90, n = stats([r["pos_err"] for r in rs])
        hc = [r for r in rs if (r["confidence"] or 0) >= 0.5]
        cm, cp, cn = stats([r["pos_err"] for r in hc])
        instance = np.mean([bool(r["instance_ok"]) for r in rs])
        passes = n >= 30 and med <= 0.005 and p90 <= 0.015
        out["position"].append(dict(task=task, label=label, n=n, median_mm=med * 1e3 if np.isfinite(med) else None, p90_mm=p90 * 1e3 if np.isfinite(p90) else None,
                                    passes=passes, high_conf_share=len(hc) / n, high_conf_median_mm=None if cm is None else cm * 1e3, high_conf_p90_mm=None if cp is None else cp * 1e3,
                                    instance_ok=float(instance)))
        for bucket in ("rest", "held", "in_box", "moved", "occluded>30%"):
            sub = [r for r in rs if r["occluded"] > 0.3] if bucket == "occluded>30%" else [r for r in rs if r["bucket"] == bucket]
            if not sub:
                continue
            m, p, k = stats([r["pos_err"] for r in sub])
            y = stats([r.get("yaw_err") for r in sub]) if label in PACK or label in ("t", "target_t", "box") else (None, None, 0)
            out["buckets"].append(dict(task=task, label=label, bucket=bucket, n=k, median_mm=m * 1e3 if np.isfinite(m) else None, p90_mm=p * 1e3 if np.isfinite(p) else None,
                                       yaw_median=y[0], yaw_p90=y[1]))
        if label in PACK or label in ("t", "target_t", "box"):
            ym, yp, yn = stats([r.get("yaw_err") for r in rs])
            flips = [r for r in rs if r.get("yaw_err") is not None and r["yaw_err"] > 150.0]
            folded = [None if r.get("yaw_err") is None else min(r["yaw_err"], 180.0 - r["yaw_err"]) for r in rs]
            fm, fp, _ = stats(folded)
            out["heading"].append(dict(task=task, label=label, n=yn, median_deg=ym, p90_deg=yp, passes=yn >= 30 and ym <= 3.0 and yp <= 10.0, flip_rate=len(flips) / max(1, yn),
                                       folded_median=fm, folded_p90=fp, tilted_share=np.mean([r["tilt_true"] > 30 for r in rs]), ambiguous_rate=np.mean([bool(r["ambiguous"]) for r in rs]),
                                       front_back_ok=np.mean([r.get("yaw_err") is not None and r["yaw_err"] < 90.0 for r in rs]),
                                       front_back_by_bucket={b: float(np.mean([r.get("yaw_err") is not None and r["yaw_err"] < 90.0 for r in rs if r["bucket"] == b])) for b in {r["bucket"] for r in rs}}))
        sources = {}
        for r in rs:
            sources[r["source"]] = sources.get(r["source"], 0) + 1
        out["sources"].append(dict(task=task, label=label, **sources))
    pack = [r for r in records if r["task"] == "pack" and "q_true" in r]
    pack_all = [r for r in records if r["task"] == "pack" and r["label"] in PACK]
    for name, t_key, e_key in (("qualifies", "q_true", "q_est"), ("world_facing", "wf_true", "wf_est")):
        agree = sum(r[t_key] == r[e_key] for r in pack)
        positives = [r for r in pack if r[t_key]]
        out.setdefault("judgement", []).append(dict(check=name, n=len(pack_all), judged=len(pack), agree_rate=agree / max(1, len(pack_all)), positives=len(positives), recall=np.mean([r[e_key] for r in positives]) if positives else None,
                                                    false_positive=np.mean([r[e_key] for r in pack if not r[t_key]]) if pack else None))
    checks = [r for r in records if r["label"] == "__checks__"]
    for i, name in enumerate(("is_qpos_close", "is_xy_within", "all_robot_back_to_origin")):
        if checks:
            positives = [r for r in checks if r["checks_true"][i]]
            out.setdefault("judgement", []).append(dict(check=name, n=len(checks), judged=len(checks), agree_rate=np.mean([r["checks_true"][i] == r["checks_est"][i] for r in checks]), positives=len(positives), recall=np.mean([r["checks_est"][i] for r in positives]) if positives else None,
                                                        false_positive=np.mean([r["checks_est"][i] for r in checks if not r["checks_true"][i]])))
    return out


def classify_disagreements(records):
    """Occlusion / ambiguity / boundary / other, by the README's rule."""
    classes = {}
    for r in records:
        if r.get("label") not in PACK or "q_true" not in r or r["q_true"] == r["q_est"]:
            continue
        if r["occluded"] > 0.3 or r["source"] in ("memory", "none"):
            kind = "occlusion"
        elif (r.get("yaw_err") or 0) > 150.0:
            kind = "ambiguity"
        else:
            bad = [i for i, (a, b) in enumerate(zip(r["rules_true"], r["rules_est"])) if a != b]
            kind = "boundary_or_other:" + ",".join(("in_box", "box_rel", "world_facing", "box_up")[i] for i in bad)
        classes[kind] = classes.get(kind, 0) + 1
    return classes


def command_table(work, out_path, tags=None, est_dir="est"):
    library = Library(f"{work}/assets")
    records = []
    tags = tags or sorted(os.path.basename(p)[:-6] for p in glob.glob(f"{work}/{est_dir}/*.jsonl"))
    for tag in tags:
        records += episode_rows(work, tag, library, est_dir)
    table = build_table(records)
    table["tags"] = tags
    table["frames"] = len({(r["tag"], r["t"]) for r in records})
    table["disagreements"] = classify_disagreements(records)
    if out_path:
        json.dump(table, open(out_path, "w"), indent=1, default=float)
        json.dump(records, open(out_path + ".records.json", "w"), default=float)
    print(json.dumps({k: v for k, v in table.items() if k != "tags"}, indent=0, default=float))
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "table", "rules"))
    parser.add_argument("work")
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--single", action="store_true", help="no memory between frames: the README's single-frame figures")
    parser.add_argument("--est-dir", default="est")
    args = parser.parse_args()
    if args.command == "run":
        command_run(args.work, args.tags, args.single, args.est_dir)
    elif args.command == "rules":
        command_rules_check(args.work, args.tags)
    else:
        command_table(args.work, args.out, args.tags, args.est_dir)


if __name__ == "__main__":
    main()
