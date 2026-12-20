"""Exact processed-to-original image coordinates; no inferred crop/resize maps."""
import numpy as np


def original_bbox(bounds, pixel_from_original, original_shape):
    """Map pixel-edge bounds through the inverse affine, preserving float edges.

    Unknown legacy mappings stay unknown. A malformed supplied mapping is a
    contract error; it must not silently become a width/height ratio.
    """
    if pixel_from_original is None or original_shape is None:
        return {'status': 'unknown', 'reason': 'original_pixel_mapping_unavailable'}
    a = np.asarray(pixel_from_original, dtype=float)
    shape = np.asarray(original_shape, dtype=float)
    b = np.asarray(bounds, dtype=float)
    if (a.shape != (3, 3) or not np.isfinite(a).all() or not np.allclose(a[2], [0, 0, 1])
            or abs(np.linalg.det(a)) < 1e-12 or shape.shape != (2,) or not np.isfinite(shape).all()
            or (shape <= 0).any() or b.shape != (4,) or not np.isfinite(b).all()
            or b[2] <= b[0] or b[3] <= b[1]):
        raise ValueError('invalid original pixel affine/shape/bounds')
    corners = np.array([[b[0], b[1], 1], [b[2], b[1], 1],
                        [b[0], b[3], 1], [b[2], b[3], 1]])
    xy = (np.linalg.inv(a) @ corners.T).T[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    outside = bool((lo < -1e-6).any() or (hi > shape[::-1] + 1e-6).any())
    if outside:
        raise ValueError('mapped bbox extends beyond original image')
    lo = np.maximum(lo, 0);hi = np.minimum(hi, shape[::-1])
    return {'status': 'mapped', 'space': 'original_image_pixel_edges',
            'bbox_2d': np.r_[lo, hi].tolist(), 'image_size': shape[::-1].astype(int).tolist()}
