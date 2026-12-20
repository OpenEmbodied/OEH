"""Configured original camera views reach the first model call and its instructions."""
import base64
import io

from PIL import Image
import pytest

from oeh_policy.teacher import TeacherBrain
from test_stage_reset_policy import setup


@pytest.mark.asyncio
@pytest.mark.parametrize('bounded,budget', [(False, False), (True, False), (False, True), (True, True)])
async def test_full_resolution_profile_first_call_uses_original_scene_sizes(tmp_path, bounded, budget):
    runtime, packet, client, _ = setup(tmp_path, bounded=bounded, budget=budget)
    runtime.cfg['review']['teacher']['image_downsample_k'] = 1
    runtime.cfg['review']['teacher']['image_max_edge'] = 640
    brain = TeacherBrain(runtime, client=client)
    await brain._call(packet)
    assert 'Current scene-frame delivery uses k=1' in brain.prompt
    assert 'historical frame queries in this run use k=1' in brain.prompt
    fetched = brain.context_controller.fetched_turn
    expected = [fetched['scene_frame']['snapshot']['cameras'][c]['size']
                for c in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')]
    delivered = []
    for item in client.bodies[0]['input']:
        if item.get('type') == 'image':
            data = base64.b64decode(item['url'].split(',', 1)[1])
            with Image.open(io.BytesIO(data)) as image:
                delivered.append(list(image.size))
    assert delivered == expected
