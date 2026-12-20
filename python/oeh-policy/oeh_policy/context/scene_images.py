"""Materialize Memory's original frame references for the current LLM input.

Memory snapshot reads stay metadata-only. Context owns resize/encoding and its
existing derived-image archive; explicit historical Memory queries are unchanged.

Provider of the Service Definition `context.views` (oeh_policy.context.views_service), row `context.views.scene_images`
(F10): the view `frame-manifest` (materialize_scene_frame), unchanged. Function form (docs/plugin-protocol.md R1.8): VIEWS,
the listener `views` on the collect event context/views, `enabled`, `validate_config`.

Active for every configuration: it is the one Provider of the view, so a configuration without its row is unchanged. The row
lowers to no key; it records the Provider in `plugins.composed`. Its validator runs the definition's composition check
(views_service.check), as the other view rows' do. The time domain is the Service Definition `memory.clock`'s
(clock_service.TIME_DOMAIN, the string memory_time re-exports).
"""
import base64
import copy
import hashlib
import io
from pathlib import Path

from PIL import Image

from ..memory.clock_service import TIME_DOMAIN
from ..memory.stmem_frames import CAMERAS
from .views_service import ROW_PREFIX


def materialize_scene_frame(manifest, *, output_directory, k=4, limit=3,
                            max_bytes=8 * 1024 * 1024):
    """Return the existing image envelope from a detached current-frame manifest.

    output_directory is Context's teacher/scene-images directory; artifact paths
    are relative to teacher. Calibration remains in original pixel coordinates,
    alongside original_size, original_sha256 and the explicit downsample factor.
    Missing originals are explicit; corrupt/out-of-root references fail rather
    than substituting another frame. No perception or Memory mutation occurs.
    """
    if type(k) is not int or k < 1:
        raise ValueError('k must be a positive integer')
    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError('current frame limit must be 1..3')
    if type(max_bytes) is not int or not 1024 <= max_bytes <= 16 * 1024 * 1024:
        raise ValueError('max_bytes must be 1024..16777216')
    if manifest.get('schema') != 'oeh.stmem.frame_manifest.v1':
        raise ValueError('unsupported frame manifest')
    row = manifest.get('snapshot')
    result = {'operation': 'frames', 'query_schema': 'oeh.stmem.frames.v2',
              'time_domain': TIME_DOMAIN,
              'unknown_time_count': manifest.get('unknown_time_count', 0),
              'images': [], 'missing_images': [], 'total_images': 3 if row else 0,
              'offset_unit': 'images', 'next_offset': None, 'encoded_image_bytes': 0}
    if row is None:
        result['status'] = 'missing'
        return result
    root = Path(manifest['artifact_root']).resolve()
    output = Path(output_directory)
    cursor = 0
    for camera in CAMERAS[:limit]:
        source = row['cameras'].get(camera, {'status': 'missing'})
        metadata = {key: row[key] for key in ('frame_id', 'sim_time', 'time_domain')}
        metadata.update(camera=camera, k=k, calibration=copy.deepcopy(source.get('calibration')),
                        entity_state_refs=copy.deepcopy(row.get('entity_state_refs', [])))
        if source.get('status') != 'ok':
            result['missing_images'].append({**metadata, 'status': 'missing'})
            cursor += 1
            continue
        original_path = (root / source['artifact']).resolve()
        if not original_path.is_relative_to(root):
            raise ValueError('scene image artifact is outside its archive')
        if not original_path.is_file():
            result['missing_images'].append({**metadata, 'status': 'missing'})
            cursor += 1
            continue
        original_data = original_path.read_bytes()
        if hashlib.sha256(original_data).hexdigest() != source['sha256']:
            raise ValueError('scene image content does not match its reference')
        with Image.open(io.BytesIO(original_data)) as original:
            image = original.convert('RGB')
            if list(image.size) != source['size']:
                raise ValueError('scene image size does not match its reference')
            if k != 1:
                image = image.resize(tuple(max(1, n // k) for n in image.size), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            data = buffer.getvalue()
        encoded = base64.b64encode(data).decode('ascii')
        if result['encoded_image_bytes'] + len(encoded) > max_bytes:
            result['budget_status'] = 'image_exceeds_budget' if not result['images'] else 'page_byte_limit'
            result['required_next_image_bytes'] = len(encoded)
            break
        sha = hashlib.sha256(data).hexdigest()
        output.mkdir(parents=True, exist_ok=True)
        (output / (sha + '.png')).write_bytes(data)
        metadata.update(size=list(image.size), original_size=copy.deepcopy(source['size']),
                        sha256=sha, original_sha256=source['sha256'],
                        artifact='scene-images/' + sha + '.png', status='ok')
        result['images'].append(metadata)
        result.setdefault('_image_items', []).append({'type': 'input_image',
            'image_url': 'data:image/png;base64,' + encoded})
        result['encoded_image_bytes'] += len(encoded)
        cursor += 1
    result['next_offset'] = cursor if cursor < result['total_images'] else None
    result['status'] = 'ok' if result['images'] else result.get('budget_status', 'missing')
    return result


NAME = 'scene_images'
ROW = ROW_PREFIX + NAME
VIEWS = ('frame-manifest',)


def enabled(cfg) -> bool:
    """Always: the materialization is the scene images every stmem configuration's packets show."""
    return True


def validate_config(cfg):
    """The definition's composition check (views_service.check): no view claimed twice, no required view without a Provider,
    no listener that is no view Provider. It changes nothing in the configuration."""
    from .. import plugins
    from .views_service import check
    check(plugins.HOST, cfg)


def views(runtime):
    """The projection of this module's view, the same for every runtime."""
    return (('frame-manifest', materialize_scene_frame),)
