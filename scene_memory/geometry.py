'''
Point transforms, affine and homography fits, and RANSAC from my Assignment 02 (lectures 9 and 11), not OpenCV.
The A02 homography broke on raw pixels (a 138 px shift on a still camera), since A.T A mixes x' * x (~10^5)
with 1s. Normalizing the points first (Hartley) fixes that, so the camera check uses a homography again.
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


def normalize_points(points):
    '''
    Similarity transform that moves points to mean 0 and mean distance sqrt(2) from the origin (Hartley)

    Arg(s):
        points : numpy[float64]
            N x 2 coordinates
    Returns:
        numpy[float64] : 3 x 3 normalizing transform
    '''
    center = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - center, axis=1).mean()
    # every point on one spot has no scale to fix, so leave it alone instead of dividing by 0
    scale = np.sqrt(2.0) / mean_distance if mean_distance > EPS else 1.0
    return np.array([[scale, 0.0, -scale * center[0]],
                     [0.0, scale, -scale * center[1]],
                     [0.0, 0.0, 1.0]])


def estimate_homography(source_points, destination_points):
    '''
    Estimates a homography with the A02 direct linear transform, on normalized points

    Arg(s):
        source_points, destination_points : numpy[float64]
            N x 2 finite paired coordinates in (x, y) order, N >= 4
    Returns:
        numpy[float64] : 3 x 3 source-to-destination homography with H[2, 2] = 1
    '''
    source_points = np.asarray(source_points, dtype=np.float64)
    destination_points = np.asarray(destination_points, dtype=np.float64)

    # with every coordinate near 1 the entries of A are all about the same size, so A.T A stays well conditioned
    T_source = normalize_points(source_points)
    T_destination = normalize_points(destination_points)
    source = transform_points(source_points, T_source)
    destination = transform_points(destination_points, T_destination)

    x, y = source[:, 0], source[:, 1]
    x_prime, y_prime = destination[:, 0], destination[:, 1]
    zeros, ones = np.zeros(len(x)), np.ones(len(x))

    # two rows per pair, same as lecture 9
    A = np.zeros((2 * len(x), 9))
    A[0::2] = np.column_stack([x, y, ones, zeros, zeros, zeros, -x_prime * x, -x_prime * y, -x_prime])
    A[1::2] = np.column_stack([zeros, zeros, zeros, x, y, ones, -y_prime * x, -y_prime * y, -y_prime])

    # H is only defined up to scale, so take the unit h that makes |A h| smallest: eigenvector of A.T A
    # with the smallest eigenvalue (eigh sorts them going up)
    _, eigenvectors = np.linalg.eigh(A.T @ A)
    H_normalized = eigenvectors[:, 0].reshape(3, 3)

    # undo both normalizations so H works on pixels again
    H = np.linalg.inv(T_destination) @ H_normalized @ T_source
    # H[2, 2] near 0 means the fit is degenerate (e.g. 3 of the 4 points on a line), so no rescaling
    if abs(H[2, 2]) > EPS:
        H = H / H[2, 2]
    return H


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


def ransac(source_points, destination_points, fit, sample_size, threshold=3.0, n_iterations=200, seed=480):
    '''
    Fits a transform to noisy matches even when some of them are wrong (lecture 11), my A02 loop

    Arg(s):
        source_points, destination_points : numpy[float64]
            N x 2 observed point pairs, N >= sample_size
        fit : function(source, destination) -> 3 x 3 matrix
            estimate_affine or estimate_homography
        sample_size : int
            fewest pairs that pin down the transform: 3 for affine (6 dof), 4 for a homography (8 dof)
        threshold : float
            positive inlier threshold in destination pixels
        n_iterations : int
            positive number of random samples to try
        seed : int
            random seed for repeatable sampling
    Returns:
        numpy[float64] : 3 x 3 refitted source-to-destination matrix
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

    # the fewest pairs per sample gives the best shot that every one of them is an inlier
    for _ in range(n_iterations):
        sample = rng.choice(n_points, size=sample_size, replace=False)
        h_candidate = fit(source_points[sample], destination_points[sample])
        inliers = reprojection_errors(source_points, destination_points, h_candidate) < threshold

        # strictly more, so on a tie the earlier candidate stays
        if np.sum(inliers) > best_count:
            best_count = np.sum(inliers)
            best_inliers = inliers
            best_h = h_candidate

    # the winner only used a few pairs, refitting on all of its inliers averages the noise out
    if best_count >= sample_size:
        best_h = fit(source_points[best_inliers], destination_points[best_inliers])

    inliers_final = reprojection_errors(source_points, destination_points, best_h) < threshold

    return best_h, inliers_final


def ransac_affine(source_points, destination_points, threshold=3.0, n_iterations=200, seed=480):
    return ransac(source_points, destination_points, estimate_affine, 3, threshold, n_iterations, seed)


def ransac_homography(source_points, destination_points, threshold=3.0, n_iterations=200, seed=480):
    return ransac(source_points, destination_points, estimate_homography, 4, threshold, n_iterations, seed)
