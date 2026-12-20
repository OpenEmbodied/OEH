"""Deterministic native-step load balancing; a plan never admits a remote job."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone


class PlanError(ValueError):
    pass


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def age_seconds(timestamp):
    try:
        elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(timestamp.replace('Z', '+00:00'))).total_seconds()
        return math.inf if elapsed < -30 else max(0, elapsed)
    except (ValueError, TypeError, AttributeError):
        return math.inf


def annotate_cards(cards, tasks, config):
    """Reserve future native growth as well as current GPU memory, never just utilization."""
    result = []
    for source in cards:
        card = dict(source)
        roles = card.get('occupants', [])
        limits = config.get('simulation_gpus', {}).get(str(card['index']))
        blocked = any(r['kind'] in {'foreign', 'unknown', 'owned_other'} for r in roles)
        dedicated = any(r['kind'] == 'wam' for r in roles)
        reserve = int(config.get('native_reserve_mib', 12250))
        headroom = int(config.get('headroom_mib', 2048))
        resident = sum(r.get('memory_mib') or 0 for r in roles if r['kind'] == 'perception')
        # Configured perception footprint also applies before its service is warm.
        resident = max(resident, int(config.get('perception_reserve_mib', {}).get(str(card['index']), 0)))
        effective = min(int(limits or 0), max(0, (card['total_mib'] - resident - headroom) // reserve))
        if blocked or dedicated:
            effective = 0
        running = [t for t in tasks if t.get('gpu') == card['index'] and t['status'] in
                   {'running', 'warming', 'starting', 'preparing_or_running', 'native_complete_archive_pending'}]
        native_memory = sum(r.get('memory_mib') or 0 for r in roles if r['kind'] == 'simulation')
        processes = {r.get('pid') for r in roles if r['kind'] == 'simulation' and r.get('pid')}
        occupied = max(len(running), len(processes))
        growth = max(0, occupied * reserve - native_memory)
        free_now = max(0, min(effective - occupied, (card['total_mib'] - card['used_mib'] - growth - headroom) // reserve))
        card.update(queue_slots=effective, free_slots_now=free_now, running_tasks=running,
                    selectable=effective > 0,
                    blocked_reason=('其他任务或未识别占用' if blocked else 'OpenWAM 专用卡' if dedicated else
                                    '未配置为仿真资源' if not limits else '显存预留不足' if not effective else None),
                    native_reserve_mib=reserve, headroom_mib=headroom)
        result.append(card)
    return result


def make_plan(snapshot, request, catalog, baseline, *, max_age_s=90):
    if snapshot.get('resource_error') or snapshot.get('errors') or age_seconds(snapshot.get('gpu_captured_utc')) > max_age_s:
        raise PlanError('GPU 状态已过期或采集失败，请刷新后重新规划。')
    if not isinstance(request, dict) or set(request) - {'name', 'tasks', 'gpus', 'wam_gpu', 'seed', 'layout'}:
        raise PlanError('实验请求包含不支持的字段。')
    name = request.get('name', '').strip() if isinstance(request.get('name', ''), str) else ''
    if not name or len(name) > 100:
        raise PlanError('请输入 1–100 字符的实验名称。')
    names, gpu_ids = request.get('tasks'), request.get('gpus')
    if not isinstance(names, list) or not names or any(not isinstance(x, str) for x in names) or len(set(names)) != len(names):
        raise PlanError('请选择任务，每个任务仅加入一次。')
    if not isinstance(gpu_ids, list) or not gpu_ids or any(type(x) is not int for x in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise PlanError('请选择不重复的仿真 GPU。')
    tasks = {t['id']: t for t in catalog['tasks']}
    if any(t not in tasks for t in names):
        raise PlanError('任务不在冻结的 RoboDojo 目录中。')
    seed, layout = request.get('seed', 0), request.get('layout', 0)
    if any(type(x) is not int or not 0 <= x <= 1000000 for x in [seed, layout]):
        raise PlanError('Seed / layout 必须为非负整数。')
    cards = {c['index']: c for c in snapshot['gpus']}
    if any(g not in cards or not cards[g]['selectable'] for g in gpu_ids):
        raise PlanError('所选 GPU 已不可排队，请检查其他占用、角色或显存限制。')
    wam = request.get('wam_gpu')
    if type(wam) is not int or wam not in cards or wam in gpu_ids:
        raise PlanError('OpenWAM 与仿真必须使用不同的 GPU。')
    wam_roles = cards[wam].get('occupants', [])
    if any(r['kind'] not in {'wam', 'idle'} for r in wam_roles):
        raise PlanError('OpenWAM 卡存在其他占用。')
    reuse_wam = any(r['kind'] == 'wam' for r in wam_roles)
    if (not reuse_wam and cards[wam]['total_mib'] - cards[wam]['used_mib'] <
            snapshot.get('wam_reserve_mib', 26000) + snapshot.get('headroom_mib', 2048)):
        raise PlanError('OpenWAM 卡显存不足。')
    lanes = []
    for gpu in sorted(gpu_ids):
        card = cards[gpu]
        active = sorted(card.get('running_tasks', []), key=lambda t: t['task'])
        assigned = {}
        for task in active:
            slot = task.get('slot')
            if type(slot) is not int or not 0 <= slot < card['queue_slots'] or slot in assigned:
                slot = next((s for s in range(card['queue_slots']) if s not in assigned), None)
            if slot is None:
                raise PlanError('当前仿真数超过已确认容量，请等待资源状态恢复。')
            assigned[slot] = task
        for slot in range(card['queue_slots']):
            prior = assigned.get(slot)
            load = max(0, (prior.get('cap') or 0) - (prior.get('steps') or 0)) if prior else 0
            lanes.append({'gpu': gpu, 'slot': slot, 'load': load, 'waiting_for': prior['task'] if prior else None, 'tasks': []})
    scheduled = []
    for name_id in sorted(names, key=lambda t: (-tasks[t]['max_step'], t)):
        lane = min(lanes, key=lambda l: (l['load'], l['gpu'], l['slot']))
        task = tasks[name_id]
        row = {'task': name_id, 'category': task['category'], 'gpu': lane['gpu'], 'slot': lane['slot'],
               'order': len(lane['tasks']) + 1, 'max_step': task['max_step'], 'start_step_units': lane['load'],
               'end_step_units': lane['load'] + task['max_step'], 'seed': seed, 'layout': layout,
               'source_sha256': task['source_sha256']}
        lane['tasks'].append(name_id)
        lane['load'] = row['end_step_units']
        scheduled.append(row)
    plan = {'schema': 'oeh.console.plan.v1', 'name': name, 'baseline': baseline,
            'native_source_pin': catalog['native_source_pin'], 'catalog_sha256': fingerprint(catalog),
            'gpu_captured_utc': snapshot['gpu_captured_utc'], 'wam_gpu': wam, 'reuse_wam': reuse_wam,
            'selected_gpu_uuids': {str(g): cards[g]['uuid'] for g in sorted(gpu_ids + [wam])},
            'lanes': lanes, 'tasks': scheduled, 'total_steps': sum(t['max_step'] for t in scheduled),
            'max_lane_step_units': max(l['load'] for l in lanes),
            'status': 'prepared', 'requires_preflight': True, 'remote_jobs_started': 0,
            'ordering': 'longest native cap first, least loaded physical GPU/slot; active remaining steps as initial load',
            'limits': ['Step units are a load proxy, not wall time.', 'No cap increase, running-job cancellation or automatic GPU release.',
                       'Native layouts, policy locks, accounts, services and current capacity must pass launch preflight.']}
    # Capture time changes alone need not invalidate an otherwise identical reviewed plan.
    plan['fingerprint'] = fingerprint({k: v for k, v in plan.items() if k != 'gpu_captured_utc'})
    return plan
