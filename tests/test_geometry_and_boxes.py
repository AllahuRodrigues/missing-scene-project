import numpy as np

from scene_memory.boxes import box_iou, center_shift_ratio, transform_box
from scene_memory.geometry import (estimate_affine, estimate_homography, ransac_affine, ransac_homography,
                                   transform_points)


def test_iou_matches_practice_quiz():
    # practice quiz 08: A = (0, 0, 4, 4), B = (2, 2, 6, 6) -> 4 / 28
    assert np.isclose(box_iou(np.array([0, 0, 4, 4.]), np.array([2, 2, 6, 6.])), 4 / 28)
    assert box_iou(np.array([0, 0, 1, 1.]), np.array([5, 5, 6, 6.])) == 0.0


def test_center_shift_is_relative_to_box_size():
    small = np.array([0, 0, 3, 4.])         # diagonal 5
    assert np.isclose(center_shift_ratio(small, small + 5), np.hypot(5, 5) / 5)


def test_affine_recovered_from_three_points():
    T_true = np.array([[1.01, 0.08, 12.0], [-0.04, 1.02, 14.0], [0.0, 0.0, 1.0]])
    source = np.array([[10, 10], [200, 15], [190, 160], [20, 150]], dtype=np.float64)
    T = estimate_affine(source, transform_points(source, T_true))
    assert np.allclose(T, T_true, atol=1e-6)


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(0)
    T_true = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, -5.0], [0.0, 0.0, 1.0]])
    source = rng.uniform(0, 600, (60, 2))
    destination = transform_points(source, T_true)
    destination[:20] = rng.uniform(0, 600, (20, 2))     # a third of the matches are wrong
    T, inliers = ransac_affine(source, destination, threshold=1.0, n_iterations=200)
    assert inliers[20:].all() and not inliers[:20].any()
    assert np.allclose(T, T_true, atol=1e-6)


def test_affine_fit_stays_accurate_on_many_noisy_pixel_matches():
    # the case that broke the homography fit: hundreds of matches with ~0.5 px noise on a still camera
    rng = np.random.default_rng(1)
    source = rng.uniform(0, 640, (600, 2))
    destination = source + rng.normal(0, 0.5, source.shape)
    T = estimate_affine(source, destination)
    # judged the way the camera check judges it: how far would the image corners move?
    corners = np.array([[0, 0], [639, 0], [639, 479], [0, 479]], dtype=np.float64)
    assert np.linalg.norm(transform_points(corners, T) - corners, axis=1).max() < 1.0


def test_homography_recovered_from_four_points():
    H_true = np.array([[1.02, 0.03, 40.0], [-0.02, 0.99, -15.0], [2e-4, -1e-4, 1.0]])
    source = np.array([[10, 10], [600, 20], [590, 340], [20, 330]], dtype=np.float64)
    assert np.allclose(estimate_homography(source, transform_points(source, H_true)), H_true, atol=1e-8)


def test_normalized_homography_stays_accurate_on_many_noisy_pixel_matches():
    # the same case that broke our first homography on raw pixels; normalizing the points fixes it
    rng = np.random.default_rng(1)
    source = rng.uniform(0, 640, (600, 2))
    destination = source + rng.normal(0, 0.5, source.shape)
    H = estimate_homography(source, destination)
    corners = np.array([[0, 0], [639, 0], [639, 479], [0, 479]], dtype=np.float64)
    assert np.linalg.norm(transform_points(corners, H) - corners, axis=1).max() < 1.0


def test_ransac_homography_ignores_outliers():
    rng = np.random.default_rng(0)
    H_true = np.array([[0.98, 0.02, 30.0], [-0.01, 1.01, 12.0], [1e-4, 5e-5, 1.0]])
    source = rng.uniform(0, 600, (60, 2))
    destination = transform_points(source, H_true)
    destination[:20] = rng.uniform(0, 600, (20, 2))
    H, inliers = ransac_homography(source, destination, threshold=1.0, n_iterations=200)
    assert inliers[20:].all() and not inliers[:20].any()
    assert np.allclose(H, H_true, atol=1e-6)


def test_transform_box_translation():
    H = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]])
    assert np.allclose(transform_box(np.array([0, 0, 5, 5.]), H), [10, 20, 15, 25])
