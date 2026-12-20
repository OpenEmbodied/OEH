"""Archive prevalence/support are reproducible diagnostics, never inferred GT accuracy."""
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest


def audit_module():
    repo = Path(__file__).resolve().parents[3]
    script = repo / 'experiments/research/precision-perception/runs/20261027-perception-followup/operator/audit_perception.py'
    spec = importlib.util.spec_from_file_location('perception_archive_audit', script)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.TASKS = ['plug_in_charger']
    return module


def archived(root):
    (root / 'launch-definition.json').write_text(json.dumps({'runtime_source_pin': 'f' * 40}))
    task = root / 'results/plug_in_charger'
    config = task / 'policy/robodojo/case/review.frozen.json';config.parent.mkdir(parents=True)
    config.write_text(json.dumps({'stmem': {'labels': ['charger', 'socket'], 'multiview': {
        'reference': 'cam_head', 'fusion': 'diagnostic', 'min_support': 1}}}))
    folder = task / 'policy-runtime/run/planner/frame-000000';folder.mkdir(parents=True)
    quality = {'supported_fraction': .5, 'conflict_fraction': .1}
    meta = {'capture_digest': 'capture', 'quality': quality}
    path = folder / 'multiview.json';path.write_text(json.dumps(meta))
    support = np.zeros((4, 4));support[:, :2] = 1
    np.savez(folder / 'multiview.npz', metadata=json.dumps({'provenance': meta, 'views': [{'camera': 'cam_head'}]}),
             depth=np.ones((4, 4)), support=support, masks=np.ones((1, 4, 4), bool), labels=['charger'],
             scores=[.9], view_0_raw_confidence=np.full((4, 4), 8.))
    np.savez(folder / 'object-000.npz', points=np.ones((8, 3)))
    (folder / 'capture.json').write_text(json.dumps({'sim_time_s': 0}))
    reject = folder.parent / 'frame-000001';reject.mkdir();(reject / 'geometry-unavailable.json').write_text('{}')
    os.utime(path, (time.time() - 5, time.time() - 5))
    return path


def test_presence_denominator_excludes_rejection_and_confidence_stays_uncalibrated(tmp_path):
    archived(tmp_path)
    value = audit_module().audit(tmp_path)
    task = value['tasks'][0]
    assert task['stable_inference_frames'] == task['scale_rejected_frames'] == 1
    assert task['detected_frames_per_label'] == {'charger': 1, 'socket': 0}
    obj = task['selected_frames'][0]['objects'][0]
    assert obj['mask_supported_fraction'] == .5 and obj['valid_depth_fraction'] == 1.
    assert obj['raw_depth_confidence_uncalibrated']['median'] == 8. # not a probability/accuracy
    assert obj['published_cloud_points'] == 8
    assert value['inference_calls_started'] == value['robot_actions'] == 0 and not value['ground_truth_used']


def test_capture_identity_mismatch_refuses_the_summary(tmp_path):
    path = archived(tmp_path)
    data = json.loads(path.read_text());data['capture_digest'] = 'wrong';path.write_text(json.dumps(data))
    os.utime(path, (time.time() - 5, time.time() - 5))
    with pytest.raises(ValueError, match='capture metadata mismatch'):
        audit_module().audit(tmp_path)


def test_nonfinite_or_missing_statistics_do_not_become_zero_accuracy():
    stats = audit_module().stats
    assert stats([float('nan'), float('inf')]) == {'count': 0}
    assert stats([]) == {'count': 0}
