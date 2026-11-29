'''
Point transforms, affine least squares, and RANSAC, taken from my Assignment 02 (Image Alignment and
Warping) so the camera-motion check uses the methods from lectures 9 and 11 that we implemented ourselves
instead of a black-box OpenCV call.

Why affine and not a homography: we first used the A02 homography fit (eigenvector of A.T A). On real
SIFT matches between two frames of a camera that did not move at all (639 matches, all within 2 px of
each other), fitting it on every match returned a 138-pixel shift. Pixel coordinates in the hundreds put
entries like x' * x (~10^5) next to entries equal to 1 in A, and forming A.T A squares that imbalance, so
the smallest eigenvector is mostly rounding error. The affine system only has x, y, and 1 in A, stays
well-behaved, and a tripod bump or small pan is almost exactly affine anyway.
'''
import numpy as np


EPS = 1e-12


def transform_points(points, H):
    '''
    Transforms 2D points using a homogeneous transformation matrix

    Arg(s):
        points : numpy[float64]
            N x 2 source coordinates in (x, y) order
        H : numpy[float64]
            3 x 3 source-to-destination transformation
    Returns:
        numpy[float64] : N x 2 destination coordinates; invalid rows are NaN
    '''
    points = np.asarray(points, dtype=np.float64)
    points_h = np.column_stack([points, np.ones(len(points))])

    # my points are rows, so multiplying by H.T is the same as H @ x for every column x
    transformed = points_h @ H.T
    w = transformed[:, 2]
    # w near 0 means the transform sent the point off to infinity, dividing by it would just blow up
    valid = np.isfinite(w) & (np.abs(w) > EPS)

    # NaN instead of dropping the row so the output still lines up 1 to 1 with the input points
    destination = np.full((len(points), 2), np.nan)
    destination[valid] = transformed[valid, 0:2] / w[valid, None]

    return destination


def estimate_affine(source_points, destination_points):
    '''
    Estimates six affine parameters using least squares

    Arg(s):
        source_points, destination_points : numpy[float64]
            N x 2 finite paired coordinates in (x, y) order, N >= 3
    Returns:
        numpy[float64] : 3 x 3 homogeneous source-to-target affine matrix
    '''
    source_points = np.asarray(source_points, dtype=np.float64)
    destination_points = np.asarray(destination_points, dtype=np.float64)
    n_points = len(source_points)
    x = source_points[:, 0]
    y = source_points[:, 1]

    # even rows are the x' equations and odd rows the y' ones (slide 15)... x' only uses t11 t12 t13 and
    # y' only uses t21 t22 t23, so each row is half zeros
    A = np.zeros((2 * n_points, 6))
    A[0::2, 0] = x
    A[0::2, 1] = y
    A[0::2, 2] = 1.0
    A[1::2, 3] = x
    A[1::2, 4] = y
    A[1::2, 5] = 1.0

    b = destination_points.reshape(-1)

    # lstsq instead of inv(A.T A) A.T b, same answer but it never has to build and invert A.T A
    t_vector, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    # the [0 0 1] bottom row is what lets it plug into transform_points and compose with the other 3 x 3s
    return np.array([[t_vector[0], t_vector[1], t_vector[2]],
                     [t_vector[3], t_vector[4], t_vector[5]],
                     [0.0, 0.0, 1.0]])


def reprojection_errors(source_points, destination_points, h):
    '''
    Computes forward Euclidean reprojection errors

    Arg(s):
        source_points, destination_points : numpy[float64]
            N x 2 paired coordinates
        h : numpy[float64]
            3 x 3 source-to-destination matrix
    Returns:
        numpy[float64] : N errors in pixels; invalid predictions have infinite error
    '''
    predicted = transform_points(source_points, h)
    errors = np.linalg.norm(predicted - np.asarray(destination_points, dtype=np.float64), axis=1)

    # a NaN row (point sent to infinity) turns into inf, so it can never sneak in as an inlier under any threshold
    errors[~np.isfinite(errors)] = np.inf

    return errors


def ransac_affine(source_points, destination_points, threshold=3.0, n_iterations=200, seed=480):
    '''
    Estimates an affine transform from noisy matches even when some of them are wrong (lecture 11);
    same loop as my A02 ransac_homography with the affine fit swapped in

    Arg(s):
        source_points, destination_points : numpy[float64]
            N x 2 observed point pairs, N >= 3
        threshold : float
            positive inlier threshold in destination pixels
        n_iterations : int
            positive number of random samples to try
        seed : int
            random seed for repeatable sampling
    Returns:
        numpy[float64] : 3 x 3 refitted source-to-destination affine matrix
        numpy[bool] : N inlier flags evaluated under the returned matrix
    '''
    source_points = np.asarray(source_points, dtype=np.float64)
    destination_points = np.asarray(destination_points, dtype=np.float64)
    n_points = len(source_points)

    # its own generator from the seed, so the same seed always tries the exact same subsets
    rng = np.random.default_rng(seed)
    best_count = -1
    best_inliers = np.zeros(n_points, dtype=bool)
    best_h = np.eye(3)

    # 3 is the fewest pairs that pin down an affine transform (6 dof, 2 equations each), and fewer picks
    # means a better shot that every one of them is an inlier
    for _ in range(n_iterations):
        sample = rng.choice(n_points, size=3, replace=False)
        h_candidate = estimate_affine(source_points[sample], destination_points[sample])
        inliers = reprojection_errors(source_points, destination_points, h_candidate) < threshold

        # strictly more, so on a tie the earlier candidate stays
        if np.sum(inliers) > best_count:
            best_count = np.sum(inliers)
            best_inliers = inliers
            best_h = h_candidate

    # the winner only used 3 pairs, refitting on all of its inliers averages the noise out
    if best_count >= 3:
        best_h = estimate_affine(source_points[best_inliers], destination_points[best_inliers])

    inliers_final = reprojection_errors(source_points, destination_points, best_h) < threshold

    return best_h, inliers_final
