import numpy as np
import pytest

from oeh_eval.camera_projection import intrinsics_from_usd_projection


def matrix():
    # An off-center public perspective frustum, deliberately not square pixels.
    return np.array([[1.2, 0, 0, 0], [0, 1.9, 0, 0],
                     [.13, -.27, -1.002, -1], [0, 0, -.2002, 0.]])


def test_matches_homogeneous_usd_projection_with_offsets():
    p = matrix()
    k = np.asarray(intrinsics_from_usd_projection(p, [640, 480], (480, 640, 3)))
    xyz = np.array([[.2, .1, .5], [-.3, -.2, 2], [0, 0, 1.]])
    usd = np.column_stack([xyz[:, 0], -xyz[:, 1], -xyz[:, 2], np.ones(3)])
    clip = usd @ p
    ndc = clip[:, :2] / clip[:, 3:4]
    expected = np.column_stack([(ndc[:, 0]+1)*320, (1-ndc[:, 1])*240])
    got = xyz @ k.T
    np.testing.assert_allclose(got[:, :2]/got[:, 2:3], expected, atol=1e-12)
    assert k[0, 2] < 320 and k[1, 2] < 240  # No second offset adjustment.


def test_preserves_viewport_center_and_anisotropic_renderer_focal():
    p = matrix(); p[2, :2] = 0
    k = intrinsics_from_usd_projection(p, [640, 480], [480, 640, 4])
    assert k == [[384., 0., 320.], [0., 456., 240.], [0., 0., 1.]]


@pytest.mark.parametrize('change', ['transpose', 'orthographic', 'skew', 'nan', 'negative', 'flat'])
def test_rejects_unverified_matrix_families(change):
    p = matrix()
    if change == 'transpose': p = p.T
    elif change == 'orthographic': p[2, 3] = 0; p[3, 3] = 1
    elif change == 'skew': p[0, 1] = .1
    elif change == 'nan': p[0, 0] = np.nan
    elif change == 'negative': p[1, 1] = -1
    else: p = p.ravel()
    with pytest.raises(ValueError):
        intrinsics_from_usd_projection(p, [640, 480], [480, 640, 3])


@pytest.mark.parametrize('res', [[640, 481], [480, 640], [640.5, 480], [640, 0], [640, np.nan], [640]])
def test_requires_exact_actual_rgb_resolution(res):
    with pytest.raises(ValueError):
        intrinsics_from_usd_projection(matrix(), res, [480, 640, 3])
