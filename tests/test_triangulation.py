"""Regression tests for linear triangulation using synthetic pinhole cameras."""

import sys

import numpy as np
import pytest

from conftest import REPO_DIR

sys.path.append(REPO_DIR)

from utilsCameraPy3 import Camera, nview_linear_triangulation, nview_linear_triangulations


@pytest.fixture
def cameras():
    # Parallel pinhole cameras, with distinct centers to provide parallax.
    intrinsics = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
    result = []
    for center in ((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)):
        camera = Camera()
        camera.set_K(intrinsics.copy())
        camera.set_R(np.eye(3))
        camera.set_t(-np.array(center).reshape(3, 1))
        result.append(camera)
    return result


def correspondences(point, cameras):
    # Compute ideal pixel observations directly from the projection matrices.
    point_h = np.append(point, 1.)
    pixels = [camera.P @ point_h for camera in cameras]
    return np.column_stack([pixel[:2] / pixel[2] for pixel in pixels])


@pytest.mark.parametrize('num_views', [2, 3])
def test_nview_recovers_known_world_point(cameras, num_views):
    views = cameras[:num_views]
    expected = np.array([0.4, 0.2, 4.0])
    actual, confidence = nview_linear_triangulation(
        views, correspondences(expected, views)
    )

    assert actual.shape == (3, 1)
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-8, rtol=0)
    assert confidence == pytest.approx(1.)


def test_zero_weight_excludes_corrupted_view(cameras):
    expected = np.array([0.4, 0.2, 4.0])
    pixels = correspondences(expected, cameras)
    pixels[:, 2] += np.array([60., -80.])

    actual, confidence = nview_linear_triangulation(
        cameras, pixels, weights=[0.8, 0.6, 0.]
    )

    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-8, rtol=0)
    assert confidence == pytest.approx(0.7)


def test_nan_weights_report_interpolated_confidence(cameras):
    expected = np.array([0.4, 0.2, 4.0])
    actual, confidence = nview_linear_triangulation(
        cameras, correspondences(expected, cameras), weights=[np.nan] * 3
    )

    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-8, rtol=0)
    assert confidence == pytest.approx(0.5)


def test_batch_preserves_point_order_and_confidence(cameras):
    points = np.array([[0.4, 0.2, 4.0], [-0.3, 0.1, 6.0], [0.8, -0.4, 5.0]])
    observations = [correspondences(point, cameras) for point in points]
    # One list of marker weights per camera, as consumed by the batch API.
    weights = [[0.8, 0.5, 0.4], [0.6, 0.5, 0.8], [0., 0.5, 0.3]]
    actual, confidence = nview_linear_triangulations(cameras, observations, weights)

    assert actual.shape == (3, 3)
    assert confidence.shape == (1, 3)
    np.testing.assert_allclose(actual, points.T, atol=1e-8, rtol=0)
    np.testing.assert_allclose(confidence, [[0.7, 0.5, 0.5]], atol=1e-12)
