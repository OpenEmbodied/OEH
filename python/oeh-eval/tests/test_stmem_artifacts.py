import json
import tarfile
import pytest
from oeh_eval.stmem_artifacts import export


@pytest.mark.parametrize('mode', ['review-stmem', 'planner'])
def test_export_includes_semantic_roi_ledger_and_honors_case_filter(tmp_path, mode):
    campaign=tmp_path/'campaign'
    for case in ['selected','other']:
        directory=campaign/f'policy-runtime/robodojo/{case}/attempt/{mode}/semmem/frames/000000'
        directory.mkdir(parents=True)
        (directory/'metadata.json').write_text('{"observation_id":"frame-1"}')
        (directory/'blue.png').write_bytes(b'fixture image')
        (directory.parent.parent/'events.jsonl').write_text('{"kind":"press_cycle"}\n')
    out=tmp_path/'objects.tar.gz'
    result=export(campaign,out,case_ids=['selected'])
    with tarfile.open(out) as archive:
        names=archive.getnames()
        assert len(names)==3 and all('/selected/' in name for name in names)
        assert any(name.endswith('events.jsonl') for name in names)
    assert result['credential_scan_findings']==0


def test_aborted_case_object_export_keeps_png_metadata_and_optional_points(tmp_path):
    campaign=tmp_path/'campaign'
    d=campaign/'policy-runtime/robodojo/case/run/review-stmem/stmem/perception/memory/entities/entity_1'
    d.mkdir(parents=True);(d/'entity.json').write_text('{"entity_id":"entity_1"}')
    (d/'crop.png').write_bytes(b'\x89PNG\0');(d/'geometry.npz').write_bytes(b'\0npz')
    out=tmp_path/'objects.tar.gz';result=export(campaign,out)
    assert result['entities']==1
    with tarfile.open(out) as t:
        names=t.getnames();assert any(n.endswith('crop.png') for n in names)
        assert not any(n.endswith('.npz') for n in names)
    result=export(campaign,out,True)
    with tarfile.open(out) as t:assert any(n.endswith('geometry.npz') for n in t.getnames())


def test_export_preserves_scene_and_visual_review_evidence_for_selected_case(tmp_path):
    campaign=tmp_path/'campaign'
    for case in ['selected','other']:
        base=campaign/f'policy-runtime/robodojo/{case}/attempt/review-stmem/stmem'
        for suffix in ['scene_frames','perception/visual-reviews','perception/observation-confirmations']:
            d=base/suffix;d.mkdir(parents=True)
            (d/'metadata.json').write_text('{"source":"fixture"}')
            (d/'evidence.png').write_bytes(b'fixture png')
    output=tmp_path/'evidence.tar.gz'
    result=export(campaign,output,case_ids=['selected'])
    with tarfile.open(output) as archive:
        names=archive.getnames()
    assert len(names)==6 and all('/selected/' in n for n in names)
    assert any('/scene_frames/' in n for n in names)
    assert any('/visual-reviews/' in n for n in names)
    assert result['credential_scan_findings']==0


def test_pointcloud_opt_in_keeps_rejected_candidate_raw_perception_for_audit(tmp_path):
    root=tmp_path/'campaign'
    frame=root/'policy-runtime/robodojo/case/run/review-stmem/stmem/perception/frame-000001'
    frame.mkdir(parents=True)
    (frame/'object-000.npz').write_bytes(b'fixture pointcloud')
    (frame/'depth.npy').write_bytes(b'fixture depth')
    (frame/'calibration.json').write_text('{"scene_frame_id":"scene1","native_step":1}')
    output=tmp_path/'export.tar.gz'
    export(root,output)
    with tarfile.open(output) as archive:assert not any('frame-000001' in n for n in archive.getnames())
    export(root,output,include_pointcloud=True)
    with tarfile.open(output) as archive:
        names=archive.getnames()
        assert any(n.endswith('object-000.npz') for n in names)
        assert any(n.endswith('depth.npy') for n in names)
        assert any(n.endswith('calibration.json') for n in names)
