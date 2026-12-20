"""Opt-in, LLM-selected LOCAL observation motion over the existing EEF executor.

This is not a whole-arm collision planner. Optical aiming charts are hypotheses,
never measurements or STMem truth. No model call, hidden state or motion at query.
"""
from __future__ import annotations

import copy
import math
import time
import uuid

import numpy as np

from .contracts import CAMERAS, digest, plain
from .perception.multiview import make_capture
from .review import angle_between, track, validate_assessment


DEFAULTS = dict(execution="bounded_eef", episode_motion_steps=20,
                translation_m=.02, rotation_rad=.2, state_tolerance_m=.002,
                state_tolerance_rad=.01, image_change_threshold=2.,
                allow_acquisition_progress=False)


def enabled(cfg):
    return cfg.get('mode') == 'planner' and cfg.get('active_view') is not None


def validate_config(cfg):
    if 'active_view' not in cfg:
        return
    value = cfg['active_view']
    if cfg.get('mode') != 'planner' or not isinstance(value, dict):
        raise ValueError('active_view requires planner and an explicit configuration')
    if set(value) - DEFAULTS.keys() or value.get('execution') != 'bounded_eef':
        raise ValueError('active_view requires explicit execution=bounded_eef; no collision certification')
    value = {**DEFAULTS, **value}
    if type(value['episode_motion_steps']) is not int or not 1 <= value['episode_motion_steps'] <= cfg['native_step_limit']:
        raise ValueError('invalid active_view episode motion budget')
    if type(value['allow_acquisition_progress']) is not bool:
        raise ValueError('active_view allow_acquisition_progress must be boolean')
    for key in DEFAULTS.keys() - {'execution', 'episode_motion_steps', 'allow_acquisition_progress'}:
        if isinstance(value[key], bool) or not isinstance(value[key], (int, float)) or not np.isfinite(value[key]) or value[key] <= 0:
            raise ValueError('invalid active_view ' + key)
    if value['translation_m'] > .05 or value['rotation_rad'] > .35:
        raise ValueError('active_view v1 only supports local observation motion')
    if value['state_tolerance_m'] > .002 or value['state_tolerance_rad'] > .01 or value['image_change_threshold'] > 2:
        raise ValueError('active_view freshness tolerances cannot exceed v1 limits')
    cfg['active_view'] = value


def query_schema():
    props = {
        'kind': {'type': 'string', 'enum': ['query_view']},
        'request_id': {'type': 'string', 'minLength': 1},
        'observation_id': {'type': 'string', 'minLength': 1},
        'query_id': {'type': 'string', 'minLength': 1, 'maxLength': 128},
        'arm': {'type': 'string', 'enum': ['left', 'right']},
        'camera': {'type': 'string', 'enum': list(CAMERAS)},
        'pixel': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
        'depth_range_m': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
        'goal': {'type': 'string', 'enum': ['coverage', 'parallax']},
        'max_motion_steps': {'type': 'integer', 'minimum': 1},
        'free_arm_evidence': {'type': 'string', 'minLength': 1, 'maxLength': 800},
        'reason': {'type': 'string', 'minLength': 1, 'maxLength': 800}}
    return {'type': 'object', 'additionalProperties': False, 'properties': props, 'required': list(props)}


def motion_schema(assessment):
    props = {'request_id': {'type': 'string'}, 'mode': {'type': 'string', 'enum': ['observe']},
             'plan_id': {'type': 'string', 'minLength': 1}, 'steps': {'type': 'integer', 'minimum': 1},
             'reason': {'type': 'string', 'minLength': 1}, 'assessment': copy.deepcopy(assessment)}
    return {'type': 'object', 'additionalProperties': False, 'properties': props, 'required': list(props)}


def capture(runtime):
    return make_capture(runtime.observation['vision'], runtime.stmem_camera_metadata, list(CAMERAS),
        capture_id=runtime.observation_id, episode_id='current-runtime', sim_time_s=runtime._packet_sim_time())


def pose_matrix(pose):
    from scipy.spatial.transform import Rotation
    pose = np.asarray(pose, float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1) > 1e-3:
        raise ValueError('invalid EEF pose')
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
    t[:3, 3] = pose[:3]
    return t


def matrix_pose(t):
    from scipy.spatial.transform import Rotation
    return np.r_[t[:3, 3], np.roll(Rotation.from_matrix(t[:3, :3]).as_quat(), 1)]


def chart_points(view, pixel, depths):
    """LLM ray/depth interval, NOT a measured object position or surface normal."""
    for value in (pixel, depths):
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
            raise ValueError('pixel and depth interval require two numeric values')
    uv, z = np.asarray(pixel, float), np.asarray(depths, float)
    h, w = view['rgb'].shape[:2]
    if (uv.shape != (2,) or z.shape != (2,) or not np.isfinite(np.r_[uv, z]).all()
            or not (2 <= uv[0] < w-2 and 2 <= uv[1] < h-2) or not .05 <= z[0] <= z[1] <= 3):
        raise ValueError('need original-image pixel with 2px margin and ordered optical Z range in [0.05,3]m')
    k, t = (np.asarray(view['calibration'][key]) for key in ('K', 'world_from_camera'))
    rays = np.linalg.solve(k, np.array([[uv[0]+x, uv[1]+y, 1.] for x, y in
                                      ((0,0),(-2,-2),(-2,2),(2,-2),(2,2))]).T).T
    points = np.concatenate([rays * d for d in (z[0], z.mean(), z[1])])
    return points @ t[:3, :3].T + t[:3, 3]


def quality(points, camera, reference):
    k, t = (np.asarray(camera[key]) for key in ('K', 'world_from_camera'))
    h, w = camera['rgb_shape']
    p = (points-t[:3, 3]) @ t[:3, :3]
    uv = p @ k.T
    uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-9)
    inside = (p[:, 2] > .05) & (uv[:, 0] >= 2) & (uv[:, 0] < w-2) & (uv[:, 1] >= 2) & (uv[:, 1] < h-2)
    a, b = points-t[:3, 3], points-np.asarray(reference['world_from_camera'])[:3, 3]
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    sine = np.linalg.norm(np.cross(a, b), axis=1)
    return dict(projected_coverage=float(inside.mean()),
                min_crossing_sine=float(sine.min()),
                center_offset=float(np.linalg.norm((uv-np.array([w/2,h/2])) / [w,h], axis=1).mean()),
                scope='optical_chart_proxy_not_visibility_or_accuracy')


def _frustum_gap(local, k, shape):
    """Angular distance to the existing 2px-margin pinhole ray rectangle."""
    unit = local / np.linalg.norm(local)
    h, w = shape
    xl, xh = (2-k[0,2])/k[0,0], (w-2-k[0,2])/k[0,0]
    yl, yh = (2-k[1,2])/k[1,1], (h-2-k[1,2])/k[1,1]
    if unit[2] > 0 and xl <= unit[0]/unit[2] <= xh and yl <= unit[1]/unit[2] <= yh:
        return 0.
    candidates = [(x,y) for x in (xl,xh) for y in (yl,yh)]
    for x in (xl,xh):
        denominator = unit[0]*x+unit[2]
        if abs(denominator) > 1e-15:
            candidates.append((x, float(np.clip(unit[1]*(1+x*x)/denominator,yl,yh))))
    for y in (yl,yh):
        denominator = unit[1]*y+unit[2]
        if abs(denominator) > 1e-15:
            candidates.append((float(np.clip(unit[0]*(1+y*y)/denominator,xl,xh)),y))
    best = max(float(unit @ np.array([x,y,1]) / np.linalg.norm([x,y,1])) for x,y in candidates)
    return math.acos(float(np.clip(best,-1,1)))


def acquisition_progress(points, before, after):
    """All declared rays improve; this predicts neither visibility nor accuracy.

    The fixed1e-6-radian slack is numerical, never fitted to scored examples.
    The caller additionally requires both optical coverage fractions to be0.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1:] != (3,) or not len(points) or not np.isfinite(points).all():
        return None
    values = []
    for camera in (before, after):
        k, t = (np.asarray(camera[key], float) for key in ('K','world_from_camera'))
        if (k.shape!=(3,3) or t.shape!=(4,4) or not np.isfinite(k).all() or not np.isfinite(t).all()
                or k[0,0]<=0 or k[1,1]<=0 or abs(k[0,1])>1e-12 or abs(k[1,0])>1e-12
                or not np.allclose(k[2],[0,0,1],atol=1e-12,rtol=0)
                or len(camera['rgb_shape'])!=2 or min(camera['rgb_shape'])<=4):
            return None  # The exact rectangular-ray formula assumes zero skew.
        local = (points-t[:3,3]) @ t[:3,:3]
        if not np.isfinite(local).all() or np.any(local[:,2] <= .05):
            return None
        lengths = np.linalg.norm(local,axis=1)
        if not np.isfinite(lengths).all():
            return None
        bearing = np.arccos(np.clip(local[:,2]/lengths,-1,1))
        gaps = np.array([_frustum_gap(p,k,camera['rgb_shape']) for p in local])
        values.append((bearing,gaps))
    bearing_gain = values[0][0]-values[1][0]
    gap_gain = values[0][1]-values[1][1]
    if not (np.all(bearing_gain > 1e-6) and np.all(gap_gain > 1e-6)):
        return None
    return dict(scope='declared_optical_chart_progress_not_visibility_or_accuracy',
                hypotheses=len(points), minimum_bearing_reduction_rad=float(bearing_gain.min()),
                minimum_frustum_gap_reduction_rad=float(gap_gain.min()),
                maximum_remaining_frustum_gap_rad=float(values[1][1].max()))


def _stationary_rows(rows, start, arm):
    """The same latest-raw other-arm projection used at observe admission."""
    other = 'right' if arm == 'left' else 'left'
    rows = copy.deepcopy(rows)
    for row in rows:
        row[other+'_ee_pose'] = plain(start[other])
    return rows


def _check_row_rate(previous, row, limits):
    """One shared encoded-row check for view generation and real admission."""
    current = {}
    for arm in ('left','right'):
        target = np.asarray(row[arm+'_ee_pose'])
        if target.shape != (7,) or not np.isfinite(target).all():
            raise ValueError('invalid encoded view pose')
        if (np.linalg.norm(target[:3]-previous[arm][:3]) > limits['row_max_translation_m']+1e-9
                or angle_between(target[3:],previous[arm][3:]) > limits['row_max_rotation_rad']+1e-9):
            raise ValueError('hold drift invalidates the approved row rate; requery')
        current[arm] = target
    return current


def _encoded_candidate(start, grips, arm, target, limits, bounds, translation, rotation, cap_steps):
    """Re-encode a bounded target, never relax execution's numerical boundary.

    Float32 row serialization can round a20mm clip beyond admission's1nm slack.
    A fixed finite inward sequence shrinks both target and internal tracking
    rates. Only actually encoded rows/endpoints passing the original caps win.
    No GT, task-specific threshold or extra native row budget is involved.
    """
    from scipy.spatial.transform import Rotation
    ee = pose_matrix(start[arm])
    delta = target[:3,3]-ee[:3,3]
    rotvec = Rotation.from_matrix(target[:3,:3] @ ee[:3,:3].T).as_rotvec()
    for scale in (1., 1.-1e-6, 1.-1e-5, 1.-1e-4, .999):
        candidate = target.copy()
        if scale != 1.:
            candidate[:3,3] = ee[:3,3]+scale*delta
            candidate[:3,:3] = Rotation.from_rotvec(scale*rotvec).as_matrix() @ ee[:3,:3]
        pose = matrix_pose(candidate)
        rate_m = limits['row_max_translation_m']*scale
        rate_rad = limits['row_max_rotation_rad']*scale
        count = max(1, math.ceil(np.linalg.norm(pose[:3]-start[arm][:3])/rate_m-1e-9),
                    math.ceil(angle_between(pose[3:],start[arm][3:])/rate_rad-1e-9))
        if count > cap_steps:
            continue
        targets = {**start, arm:pose}
        rows = _stationary_rows(track(start,[targets]*count,[grips]*count,rate_m,rate_rad),start,arm)
        previous = start
        try:
            for row in rows:
                previous = _check_row_rate(previous,row,limits)
                for a in ('left','right'):
                    xyz = np.asarray(row[a+'_ee_pose'][:3])
                    if (np.any(xyz < np.asarray(bounds[a])[:,0]) or
                            np.any(xyz > np.asarray(bounds[a])[:,1]) or
                            float(row[a+'_ee_joint_state'][0]) != float(grips[a])):
                        raise ValueError('encoded view row changes bounds or exact grip command')
        except ValueError:
            continue
        end = np.asarray(rows[-1][arm+'_ee_pose'],float)
        if (np.linalg.norm(end[:3]-start[arm][:3]) > translation or
                angle_between(end[3:],start[arm][3:]) > rotation):
            continue
        return rows, {**start,arm:end}, pose_matrix(end)
    return None  # Encoding/bounds/grip infeasibility never earns wider limits.


def generate(cap, state, grips, action, limits, bounds, settings):
    """Bounded candidates + unchanged view baseline, no hidden IK/scene assumptions."""
    from scipy.spatial.transform import Rotation
    views = {v['camera']: v for v in cap['views']}
    arm, wrist = action['arm'], 'cam_' + action['arm'] + '_wrist'
    source = views[action['camera']]
    if source['camera'] == wrist:
        raise ValueError('v1 target must be anchored to a different, held camera')
    points = chart_points(source, action['pixel'], action['depth_range_m'])
    camera = views[wrist]['calibration']
    start = {a: np.array(state[a+'_ee_pose'], float) for a in ('left','right')}
    ee, wc = pose_matrix(start[arm]), np.array(camera['world_from_camera'])
    mount = np.linalg.inv(ee) @ wc
    before = quality(points, camera, source['calibration'])
    translation = min(settings['translation_m'], limits['correction_max_translation_m'])
    rotation = min(settings['rotation_rad'], limits['correction_max_rotation_rad'])
    cap_steps = min(action['max_motion_steps'], limits['correction_max_steps'])
    candidates = []
    # Explicit finite local search; no layout coordinates or cached object geometry.
    directions = [np.zeros(3), np.array([0., 0., 1.]), *[wc[:3, axis]*sign for axis in (0,1) for sign in (-1,1)]]
    for index, direction in enumerate(directions):
        target = ee.copy()
        target[:3,3] += direction * translation
        # Iterated aim accounts for camera lever-arm, with total rotation capped.
        for _ in range(3):
            current = target @ mount
            desired = points.mean(axis=0) - current[:3,3]
            desired /= max(np.linalg.norm(desired), 1e-9)
            forward = current[:3,2]
            cross = np.cross(forward, desired)
            angle = math.atan2(np.linalg.norm(cross), float(forward @ desired))
            if angle < 1e-8 or np.linalg.norm(cross) < 1e-8:
                break
            update = Rotation.from_rotvec(cross / np.linalg.norm(cross) * min(angle, rotation)).as_matrix()
            total = Rotation.from_matrix(update @ target[:3,:3] @ ee[:3,:3].T).as_rotvec()
            total *= min(1., rotation / max(np.linalg.norm(total), 1e-9))
            target[:3,:3] = Rotation.from_rotvec(total).as_matrix() @ ee[:3,:3]
        encoded = _encoded_candidate(start,grips,arm,target,limits,bounds,translation,rotation,cap_steps)
        if encoded is None:
            continue
        rows, targets, actual_end = encoded
        count = len(rows)
        predicted = {**camera, 'world_from_camera': (actual_end @ mount).tolist()}
        after = quality(points, predicted, source['calibration'])
        if after['projected_coverage'] < before['projected_coverage']:
            continue
        gain = (after['projected_coverage'] > before['projected_coverage'] or
                (after['projected_coverage'] > 0 and
                 (before['center_offset']-after['center_offset'] > .02 if action['goal'] == 'coverage'
                  else after['min_crossing_sine']-before['min_crossing_sine'] > .01)))
        if gain:
            candidates.append(dict(index=index, rows=rows, target=targets, predicted=after, steps=count))
        elif (settings.get('allow_acquisition_progress',False) and action['goal']=='coverage'
              and before['projected_coverage']==0 and after['projected_coverage']==0):
            progress = acquisition_progress(points,camera,predicted)
            if progress is not None:
                candidates.append(dict(index=index,rows=rows,target=targets,predicted=after,steps=count,
                                       acquisition_progress=progress))
    # Coverage first, then minimum row cost, then the requested geometric purpose.
    candidates.sort(key=lambda c: ('acquisition_progress' in c, -c['predicted']['projected_coverage'], c['steps'],
        c['predicted']['center_offset'] if action['goal']=='coverage' else -c['predicted']['min_crossing_sine']))
    return candidates, points, mount, before


def _settings(runtime):
    if not enabled(runtime.cfg):
        raise ValueError('active_view is disabled')
    return {**DEFAULTS, **runtime.cfg['active_view']}


def _binding(runtime, binding):
    tree = getattr(runtime, 'task_tree', None)
    if tree is not None:
        tree.check_binding(binding)
    elif binding is not None:
        raise ValueError('task_binding requires hierarchical SemMem')


async def query_view(runtime, action, packet, binding):
    from .planner import stamp
    cfg = _settings(runtime)
    if set(action) != set(query_schema()['required']) or action.get('kind') != 'query_view':
        raise ValueError('invalid query_view fields')
    for key, limit in (('query_id',128),('free_arm_evidence',800),('reason',800)):
        if not isinstance(action[key], str) or not 0 < len(action[key].strip()) <= limit:
            raise ValueError('invalid query_view ' + key)
    if action['arm'] not in ('left','right') or action['camera'] not in CAMERAS or action['goal'] not in ('coverage','parallax'):
        raise ValueError('unknown query_view arm/camera/goal')
    if type(action['max_motion_steps']) is not int or action['max_motion_steps'] < 1:
        raise ValueError('positive observation step budget required')
    _binding(runtime, binding)
    ready = getattr(runtime, 'planner_observation_ready', None)
    if ready is not None:
        await ready.wait()
    if (action['request_id'] != packet['request_id'] or runtime.review.closed(packet['request_id'])
            or action['observation_id'] != runtime.observation_id
            or runtime.planner_packet_stamp != stamp(runtime)
            or getattr(runtime, 'planner_observation_error', False)):
        return dict(status='stale', query_id=action['query_id'], executed_steps=0)
    key = (packet['request_id'], action['query_id'])
    queries = runtime.__dict__.setdefault('view_queries', {})
    plans = runtime.__dict__.setdefault('view_plans', {})
    signature = digest(dict(action=action, binding=binding))
    if key in queries:
        saved = queries[key]
        if saved['signature'] != signature:
            raise ValueError('view query_id reused with different inputs')
        reply = copy.deepcopy(saved['reply'])
        if reply.get('plan_id') and plans[reply['plan_id']]['status'] != 'proposed':
            return dict(status='retired', query_id=action['query_id'], executed_steps=0)
        return reply
    started = time.monotonic()
    reply = dict(query_id=action['query_id'], executed_steps=0)
    try:
        if getattr(runtime, 'view_mount_invalid', False):
            raise ValueError('observed hand-eye inconsistency; active view disabled for this episode')
        if runtime.method.gripper_commands[action['arm']] < .99:
            raise ValueError('observation arm must already have an open command; this is not proof of being empty')
        cap = capture(runtime)
        candidates, points, mount, before = generate(cap, runtime.observation['state'],
            runtime.method.gripper_commands, action, runtime.method.limits,
            {a: runtime.method.bounds(a) for a in ('left','right')}, cfg)
        remaining = min(runtime.cfg['native_step_limit']-runtime.gate.step,
                        cfg['episode_motion_steps']-getattr(runtime,'view_motion_reserved',0))
        candidates = [c for c in candidates if c['steps'] <= remaining]
        reply.update(status='no_geometric_gain' if remaining > 0 else 'budget_insufficient', before=before)
        if candidates:
            selected = candidates[0]
            for plan in plans.values():
                if plan['status']=='proposed':
                    plan['status']='replaced'
                    plan.pop('cap',None)
            ident = uuid.uuid4().hex
            plans[ident] = dict(status='proposed', request_id=packet['request_id'], action=copy.deepcopy(action),
                binding=copy.deepcopy(binding), serial=getattr(runtime,'view_motion_serial',0),
                state=copy.deepcopy(runtime.observation['state']), grips=copy.deepcopy(runtime.method.gripper_commands),
                cap=cap, points=points, mount=mount, before=before, **selected)
            reply.update(status='proposed', plan_id=ident, arm=action['arm'], steps=selected['steps'],
                expected=selected['predicted'], posture_after='stay',
                checks='bounded_EEF_workspace_and_rate_only; IK_and_collision_not_certified',
                target_source='LLM_original_pixel_and_depth_interval_aiming_chart_not_measurement',
                free_arm_source='LLM_visual_claim_plus_open_command_not_physical_empty_proof',
                hand_eye='current_capture_rigid_mount_assumption; not independently calibrated',
                additional_cost='LLM_wait_holds_and_perception_time_not_in_motion_steps')
            artifact = {'plan_id':ident, 'binding':binding, 'request':action,
                'source_capture':cap['capture_id'], 'rows':plain(selected['rows']),
                'expected':selected['predicted'], 'candidate_count':len(candidates)}
            if 'acquisition_progress' in selected:
                extra = dict(purpose='bounded_acquisition_progress',visibility='unknown',
                             further_observation_may_be_needed=True,
                             acquisition_progress=selected['acquisition_progress'])
                reply.update(extra)
                artifact.update(extra)
            runtime.emit('view_plan_artifact', artifact)
    except (ValueError, KeyError) as exc:
        reply.update(status='unavailable', reason=str(exc))
    reply['planning_ms'] = (time.monotonic()-started)*1000
    queries[key] = dict(signature=signature, reply=copy.deepcopy(reply))
    runtime.emit('view_query', reply)
    return reply


def check_plan(runtime, ident, binding):
    cfg = _settings(runtime)
    _binding(runtime, binding)
    plan = getattr(runtime,'view_plans',{}).get(ident)
    if not plan or plan['status'] != 'proposed' or plan['binding'] != binding:
        raise ValueError('unknown, consumed or differently bound view plan; query again')
    if 'acquisition_progress' in plan and not cfg['allow_acquisition_progress']:
        raise ValueError('acquisition progress is disabled; query again')
    if plan['serial'] != getattr(runtime,'view_motion_serial',0):
        raise ValueError('view plan expired after another motion')
    if getattr(runtime,'planner_observation_error',False):
        raise ValueError('latest observation failed')
    ready = getattr(runtime,'planner_observation_ready',None)
    if ready is not None and not ready.is_set():
        raise ValueError('latest observation not committed')
    for arm in ('left','right'):
        old, new = plan['state'][arm+'_ee_pose'], runtime.observation['state'][arm+'_ee_pose']
        if (np.linalg.norm(np.array(old[:3])-new[:3]) > cfg['state_tolerance_m'] or
                angle_between(old[3:],new[3:]) > cfg['state_tolerance_rad'] or
                runtime.method.gripper_commands[arm] != plan['grips'][arm]):
            raise ValueError('view plan expired after robot/gripper change')
    current = capture(runtime)
    for old, new in zip(plan['cap']['views'], current['views']):
        a,b=old['calibration'],new['calibration']
        if (a['capture_session'] != b['capture_session'] or b['capture_sequence'] < a['capture_sequence']
                or a['calibration_revision'] != b['calibration_revision'] or a['rgb_shape'] != b['rgb_shape']
                or not np.allclose(a['K'],b['K'],atol=1e-6,rtol=0)
                or np.max(abs(np.array(a['world_from_camera'])-b['world_from_camera'])) > .002
                or np.mean(abs(old['rgb'].astype(float)-new['rgb'].astype(float))) > cfg['image_change_threshold']):
            raise ValueError('view plan expired after scene/calibration change; requery')
        if old['camera'] == plan['action']['camera']:
            u,v = np.rint(plan['action']['pixel']).astype(int)
            h,w = old['rgb'].shape[:2]
            region = (slice(max(0,v-8),min(h,v+9)),slice(max(0,u-8),min(w,u+9)))
            if np.mean(abs(old['rgb'][region].astype(float)-new['rgb'][region].astype(float))) > cfg['image_change_threshold']:
                raise ValueError('view target patch changed; requery')
    if min(runtime.cfg['native_step_limit']-runtime.gate.step,
           cfg['episode_motion_steps']-getattr(runtime,'view_motion_reserved',0)) < plan['steps']:
        raise ValueError('insufficient remaining observation/native budget')
    return plan


def decision(runtime, action, packet, binding):
    required = set(motion_schema({})['required'])
    if set(action) != required or action.get('mode') != 'observe' or action.get('request_id') != packet['request_id']:
        raise ValueError('invalid observe fields or request')
    if not isinstance(action['reason'], str) or not 0 < len(action['reason'].strip()) <= 1000:
        raise ValueError('observe reason required')
    plan = check_plan(runtime, action['plan_id'], binding)
    if type(action['steps']) is not int or action['steps'] != plan['steps']:
        raise ValueError('observe executes the exact short plan step count; requery for a smaller budget')
    trigger = validate_assessment(action, packet['decision'], first=not packet.get('task_started',False), free='planner_choice')
    return dict(mode='observe', plan_id=action['plan_id'], steps=action['steps'], reason=action['reason'], trigger=trigger)


def admit_rows(runtime, params, binding):
    plan = check_plan(runtime, params['plan_id'], binding)
    if params['steps'] != plan['steps']:
        raise ValueError('view plan row count mismatch')
    # Keep the approved moving-arm rows. Hold the OTHER arm at its latest measured
    # pose, preserving both exact grip commands (no bool/threshold conversion).
    arm=plan['action']['arm']
    previous={a:np.asarray(runtime.observation['state'][a+'_ee_pose']) for a in ('left','right')}
    rows=_stationary_rows(plan['rows'],previous,arm)
    for row in rows:
        previous=_check_row_rate(previous,row,runtime.method.limits)
        runtime.method.check_row(row)
    return rows


def offered(runtime, params, rows):
    if params['mode'] != 'hold':
        runtime.view_motion_serial=getattr(runtime,'view_motion_serial',0)+1
    if params['mode'] == 'observe':
        plan=runtime.view_plans[params['plan_id']]
        plan.update(status='submitted', submitted_rows=copy.deepcopy(rows),
                    submitted_start_state=copy.deepcopy(runtime.observation['state']))
        # Reserve before native delivery. Unknown delivery cannot earn a refund.
        runtime.view_motion_reserved=getattr(runtime,'view_motion_reserved',0)+len(rows)
        runtime.planner_candidate=None


def receipt(runtime, params, result):
    if params['mode'] != 'observe': return
    plan=runtime.view_plans[params['plan_id']]
    count=result['executed_steps']
    runtime.view_motion_reserved-=max(0,plan['steps']-count)
    plan.update(status='executed' if count==plan['steps'] else 'partial', executed_steps=count)
    runtime.view_pending_result=params['plan_id']


def observation_result(runtime):
    """One fresh-capture result, no repeated large history or false accuracy claim."""
    ident=getattr(runtime,'view_pending_result',None)
    if not ident: return None
    plan=runtime.view_plans[ident]
    reply=dict(plan_id=ident, execution=plan['status'], executed_steps=plan['executed_steps'],
               observation='insufficient_evidence', accuracy_improvement=None,
               next='Inspect current RGB and verify target identity/visibility; proxies do not verify geometry accuracy.')
    try:
        cap=capture(runtime)
        if cap['views'][0]['calibration']['capture_sequence'] <= plan['cap']['views'][0]['calibration']['capture_sequence']:
            return None
        arm=plan['action']['arm']; camera='cam_'+arm+'_wrist'
        views={v['camera']:v for v in cap['views']}
        mount=np.linalg.inv(pose_matrix(runtime.observation['state'][arm+'_ee_pose'])) @ np.array(views[camera]['calibration']['world_from_camera'])
        residual=np.linalg.inv(plan['mount']) @ mount
        from scipy.spatial.transform import Rotation
        reply['hand_eye_residual_m']=float(np.linalg.norm(residual[:3,3]))
        reply['hand_eye_residual_rad']=float(Rotation.from_matrix(residual[:3,:3]).magnitude())
        if reply['hand_eye_residual_m'] > .002 or reply['hand_eye_residual_rad'] > .01:
            runtime.view_mount_invalid=True
            reply['next']='Hand-eye inconsistency: observation motion disabled for this episode; inspect calibration.'
        reply['geometry_proxy']=quality(plan['points'],views[camera]['calibration'],views[plan['action']['camera']]['calibration'])
        reference = (plan['submitted_rows'][plan['executed_steps']-1]
                     if plan['executed_steps'] else plan['submitted_start_state'])
        target=np.asarray(reference[arm+'_ee_pose'])
        actual=np.asarray(runtime.observation['state'][arm+'_ee_pose'])
        reply['tracking_error_m']=float(np.linalg.norm(target[:3]-actual[:3]))
        reply['tracking_error_rad']=angle_between(target[3:],actual[3:])
        reply['source_observation_id']=runtime.observation_id
    except (ValueError,KeyError) as exc:
        reply['reason']=str(exc)
    runtime.view_pending_result=None
    runtime.emit('view_observation_result',reply)
    # Retain compact audit only. Dense RGB snapshots are needed solely for live plans.
    for p in runtime.view_plans.values():
        if p['status'] != 'proposed': p.pop('cap',None)
    return reply
