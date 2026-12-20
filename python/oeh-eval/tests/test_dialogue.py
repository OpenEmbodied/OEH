import hashlib
import json
from pathlib import Path

from oeh_eval.dialogue import export_dialogue


def test_portable_dialogue_matches_sent_images_and_does_not_invent_missing_reply(tmp_path):
    runtime = tmp_path / 'runtime'
    teacher = runtime / 'teacher'
    (teacher / 'packets').mkdir(parents=True)
    image = teacher / 'packets/0000-cam_head.png'
    image.write_bytes(b'fixture png bytes')
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    (teacher / 'prompt.md').write_text('Actual developer prompt')
    (teacher / 'call-0001.json').write_text(json.dumps({
        'packet_request_id': 'packet-1', 'spatial_prefix': {'entities': []},
        'new_items': [{'type': 'text', 'text': 'Actual packet'},
                      {'type': 'image', 'url': {'png_sha256': digest}}]}))
    (teacher / 'call-0001-output.json').write_text(json.dumps({
        'output': [{'type': 'function_call', 'arguments': '{"mode":"hold"}'}],
        'usage': {'input_tokens': 123}}))
    (teacher / 'call-0002.json').write_text(json.dumps({'new_items': [
        {'type': 'text', 'text': 'Inspect again'},
        {'type': 'image', 'url': {'png_sha256': 'missing'}}]}))
    semantic = runtime / 'stmem/perception/semantic'
    (semantic / 'images').mkdir(parents=True)
    (semantic / 'images/crop.png').write_bytes(image.read_bytes())
    (semantic / 'calls.jsonl').write_text(json.dumps({
        'prompt': 'Read card', 'image_sizes': [{'artifact': 'images/crop.png', 'sha256': digest}],
        'status': 'completed', 'result': {'digits': [2, 3]}}) + '\n')
    out = tmp_path / 'portable'
    report = export_dialogue(runtime, out)
    text = (out / 'conversation.md').read_text()
    assert '1. Agent: [call-0001]' in text and '2. GPT' in text
    assert 'Actual developer prompt' in text and 'Actual packet' in text
    assert 'Spatial entity snapshot' in text and 'input_tokens' in text
    assert 'No completed GPT response artifact' in text and 'unavailable' in text
    assert 'Read card' in text and 'digits' in text
    assert (out / 'images' / (digest + '.png')).read_bytes() == image.read_bytes()
    assert report['teacher_calls'] == 2 and report['missing_artifacts'] == 2


def test_explicit_memory_query_images_export_with_the_actual_sent_hash(tmp_path):
    runtime=tmp_path/'runtime';teacher=runtime/'teacher';teacher.mkdir(parents=True)
    images=runtime/'stmem/perception/memory/query-images';images.mkdir(parents=True)
    image=images/'requested.png';image.write_bytes(b'32px sent png fixture')
    digest=hashlib.sha256(image.read_bytes()).hexdigest()
    (teacher/'call-0001.json').write_text(json.dumps({'new_items':[
        {'type':'text','text':'Explicit memory image response'},
        {'type':'image','url':{'png_sha256':digest}}]}))
    (teacher/'call-0001-output.json').write_text(json.dumps({'output':[]}))
    report=export_dialogue(runtime,tmp_path/'out')
    assert report['missing_artifacts']==0
    assert (tmp_path/'out/images'/f'{digest}.png').read_bytes()==image.read_bytes()
    assert 'Explicit memory image response' in (tmp_path/'out/conversation.md').read_text()


def test_reexport_preserves_hardlinked_original_image(tmp_path):
    runtime=tmp_path/'runtime';teacher=runtime/'teacher';(teacher/'packets').mkdir(parents=True)
    image=teacher/'packets/source.png';image.write_bytes(b'original evidence')
    digest=hashlib.sha256(image.read_bytes()).hexdigest()
    (teacher/'call-0001.json').write_text(json.dumps({'new_items':[{'png_sha256':digest}]}))
    out=tmp_path/'out';(out/'images').mkdir(parents=True)
    (out/'images'/f'{digest}.png').hardlink_to(image)
    export_dialogue(runtime,out)
    assert image.read_bytes()==b'original evidence'
    assert 'Agent: [call-0001]' in (out/'conversation.md').read_text()
    assert '[current_image] —' not in (out/'conversation.md').read_text()


def test_perception_records_start_and_completion_against_main_calls(tmp_path):
    runtime=tmp_path/'runtime';teacher=runtime/'teacher';teacher.mkdir(parents=True)
    for n,start,end in [(1,10,20),(2,30,40)]:
        (teacher/f'call-{n:04d}.json').write_text(json.dumps({'started_monotonic_ns':start,'new_items':[]}))
        (teacher/f'call-{n:04d}-output.json').write_text(json.dumps({'completed_monotonic_ns':end,'output':[]}))
    semantic=runtime/'stmem/perception/semantic';semantic.mkdir(parents=True)
    (semantic/'calls.jsonl').write_text(json.dumps({'call_id':'async-object','started_monotonic_ns':25,
        'completed_monotonic_ns':35,'prompt':'Describe object','status':'completed'})+'\n')
    out=tmp_path/'out';r=export_dialogue(runtime,out);text=(out/'conversation.md').read_text()
    assert 'Agent: [perception-async-object]' in text
    assert '**after call-0001**' in text and '**after call-0001; during call-0002**' in text
    assert r['perception_call_positions'][0]['basis']=='recorded host monotonic timestamps'


def test_projected_dialogue_is_separate_from_original_and_keeps_query_results(tmp_path):
    import pytest
    decision_projection = pytest.importorskip('oeh_policy.context.retained_context').decision_projection
    teacher = tmp_path / 'runtime/teacher'
    teacher.mkdir(parents=True)
    decision = {'action': None, 'memory_update': {'update_id': 'empty', 'annotations': []},
                'memory_query': [{'query_id': 'q', 'query': {'kind': 'memory_query', 'operation': 'snapshot'}}],
                'stmem_working_set': {'phase': 'clear', 'entity_ids': [], 'reason': 'clearing matters'}}
    (teacher/'call-0001.json').write_text(json.dumps({'new_items': [
        {'type': 'text', 'text': 'actual result: no entities'}]}))
    source = teacher/'call-0001-output.json'
    source.write_text(json.dumps({'output': [{'type': 'function_call', 'name': 'robodojo_execute',
        'arguments': json.dumps(decision)}], 'usage': {'output_tokens': 5}}))
    before = source.read_bytes()
    original = export_dialogue(teacher.parent, tmp_path/'original')
    readable = export_dialogue(teacher.parent, tmp_path/'readable', decision_projector=decision_projection)
    assert source.read_bytes() == before
    raw = (tmp_path/'original/conversation.md').read_text()
    text = (tmp_path/'readable/conversation.md').read_text()
    assert 'action' in raw and 'empty' in raw
    assert '"action"' not in text and '"memory_update"' not in text
    assert '"query_id": "q"' in text and '"entity_ids": []' in text
    assert 'actual result: no entities' in text and 'output_tokens' in text
    assert 'Display projection' in text and 'decision_projection' in readable
    assert 'decision_projection' not in original
