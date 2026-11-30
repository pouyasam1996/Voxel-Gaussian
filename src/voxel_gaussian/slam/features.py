"""ORB features for the tracker: extraction, edge-safe depth, matching, pose from 2D-3D matches.

A feature is a distinctive spot (a corner) with a 256-bit descriptor of its surroundings;
two descriptors are compared by counting differing bits (Hamming distance).
"""

import cv2
import numpy as np

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.common.config import OrbOdometryConfig
from voxel_gaussian.slam.schema import Features


class OrbExtractor:
    """Finds ORB features in a colour image and reads their depth (0 on object edges)."""

    def __init__(self, config: OrbOdometryConfig, max_depth: float, max_depth_spread_ratio: float):
        # ORB looks for corners on an image pyramid (each level `scale_factor` smaller), so
        # the same corner is found whether the camera is near or far.
        self.orb = cv2.ORB.create(
            nfeatures=config.features, scaleFactor=config.scale_factor, nlevels=config.levels
        )
        self.max_depth = max_depth  # metres; the sensor is unreliable beyond this
        # How much the depth may vary around a feature, as a fraction of its own depth,
        # before it counts as sitting on an object edge (see depth_at).
        self.max_depth_spread_ratio = max_depth_spread_ratio
        self.neighbourhood_3x3 = np.ones((3, 3), np.uint8)
        # orb.spread (M4): a second detector finds `spread_oversample` times more candidates,
        # with a lower corner threshold; _spread then keeps the strongest per grid cell.
        self.config = config
        self.spread_detector = None
        if config.spread:
            self.spread_detector = cv2.ORB.create(
                nfeatures=config.features * config.spread_oversample,
                scaleFactor=config.scale_factor,
                nlevels=config.levels,
                fastThreshold=config.spread_fast_threshold,
            )
        # share of grid cells holding at least one feature, per image (results.yaml)
        self.occupied_cells: list[float] = []

    def __call__(self, color: np.ndarray, depth: np.ndarray) -> Features:
        """ORB features of an RGB image, with the depth at each one (0 = untrusted)."""
        grayscale_image = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)  # ORB works on brightness
        if self.spread_detector is None:
            keypoints, descriptors = self.orb.detectAndCompute(grayscale_image, None)
        else:
            candidates = self.spread_detector.detect(grayscale_image, None)
            kept = self._spread(candidates, grayscale_image.shape)
            # descriptors for the kept corners (same pyramid settings, so the same descriptor
            # a normal detection would give; corners too close to the border are dropped)
            keypoints, descriptors = self.orb.compute(grayscale_image, kept)
        self.occupied_cells.append(self._occupied_share(keypoints, grayscale_image.shape))
        if descriptors is None:  # no corners at all (e.g. a blank wall): zero features
            empty = np.zeros(0)
            return Features(np.zeros((0, 2)), empty.astype(int), np.zeros((0, 32), np.uint8), empty)
        pixels = np.array([keypoint.pt for keypoint in keypoints], np.float64)  # (x, y)
        pyramid_level = np.array([keypoint.octave for keypoint in keypoints], int)
        return Features(pixels, pyramid_level, descriptors, self.depth_at(depth, pixels))

    def _cells(self, keypoints, image_shape) -> np.ndarray:
        """Grid cell number (row * columns + column) of each keypoint."""
        columns, rows = self.config.spread_cells
        height, width = image_shape[:2]
        points = np.array([keypoint.pt for keypoint in keypoints], float).reshape(-1, 2)
        column = np.clip((points[:, 0] * columns / width).astype(int), 0, columns - 1)
        row = np.clip((points[:, 1] * rows / height).astype(int), 0, rows - 1)
        return row * columns + column

    def _spread(self, keypoints, image_shape) -> list:
        """Keep `features` corners spread over the image.

        Each grid cell first keeps up to features / cells of its strongest corners (by ORB's
        corner score), so plain areas keep a few corners too; the slots left over (cells with
        fewer corners than their share) go to the strongest remaining corners anywhere."""
        target = self.config.features
        if len(keypoints) <= target:
            return list(keypoints)
        columns, rows = self.config.spread_cells
        quota = max(1, target // (columns * rows))
        cells = self._cells(keypoints, image_shape)
        strength = np.array([keypoint.response for keypoint in keypoints])
        # sorted by cell, strongest first inside each cell; rank = place inside its cell
        order = np.lexsort((-strength, cells))
        cell_starts = np.r_[0, np.flatnonzero(np.diff(cells[order])) + 1]
        cell_sizes = np.diff(np.r_[cell_starts, len(order)])
        rank = np.arange(len(order)) - np.repeat(cell_starts, cell_sizes)
        chosen = np.zeros(len(keypoints), bool)
        chosen[order[rank < quota]] = True
        # fill the remaining slots with the strongest corners not yet chosen
        free_slots = target - int(chosen.sum())
        if free_slots > 0:
            rest = np.flatnonzero(~chosen)
            chosen[rest[np.argsort(-strength[rest], kind="stable")[:free_slots]]] = True
        return [keypoints[index] for index in np.flatnonzero(chosen)]

    def _occupied_share(self, keypoints, image_shape) -> float:
        """Share of the grid cells (orb.spread_cells) holding at least one keypoint."""
        columns, rows = self.config.spread_cells
        if len(keypoints) == 0:
            return 0.0
        return len(np.unique(self._cells(keypoints, image_shape))) / (columns * rows)

    def depth_at(self, depth: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        """Depth at each feature, 0 where it can't be trusted.

        Corners often sit on object edges, where the nearest pixel may belong to the object or
        to the background behind it. A feature is kept only if its 3x3 neighbourhood has depth
        everywhere and spans less than `max_depth_spread_ratio` of the depth (5% = 10 cm at
        2 m).
        """
        # For every pixel: the smallest depth in its 3x3 neighbourhood (0 if any pixel there
        # has no depth) and the largest. Their difference is how much the depth jumps nearby.
        nearest_around = cv2.erode(depth, self.neighbourhood_3x3)
        farthest_around = cv2.dilate(depth, self.neighbourhood_3x3)
        # each feature's nearest pixel (feature positions are sub-pixel)
        columns = np.clip(np.round(pixels[:, 0]).astype(int), 0, depth.shape[1] - 1)
        rows = np.clip(np.round(pixels[:, 1]).astype(int), 0, depth.shape[0] - 1)
        depth_values = depth[rows, columns]
        nearest_around = nearest_around[rows, columns]
        farthest_around = farthest_around[rows, columns]
        trusted = (
            (depth_values > 0)  # the sensor measured something here
            & (depth_values < self.max_depth)  # not too far to be reliable
            & (nearest_around > 0)  # no holes in the neighbourhood
            # no depth jump nearby, i.e. not on an object edge
            & (farthest_around - nearest_around <= self.max_depth_spread_ratio * depth_values)
        )
        return np.where(trusted, depth_values, 0.0)


def match(
    descriptors_a: np.ndarray, descriptors_b: np.ndarray, max_distance_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    """Indices (indices_a, indices_b) of matched features a -> b.

    Ratio test: keep a match only if the best candidate is clearly closer than the second best
    (repeated patterns give two similar candidates). Then each b keeps only its closest a.
    """
    if len(descriptors_a) < 2 or len(descriptors_b) < 2:  # the ratio test needs two candidates
        return np.zeros(0, int), np.zeros(0, int)
    # For every descriptor in a: its two closest descriptors in b (by Hamming distance).
    two_closest = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors_a, descriptors_b, k=2)
    # Ratio test: the best must be clearly better than the runner-up, otherwise the
    # feature is ambiguous (e.g. one of many identical window corners) and is dropped.
    unambiguous = [
        closest
        for closest, second_closest in (pair for pair in two_closest if len(pair) == 2)
        if closest.distance < max_distance_ratio * second_closest.distance
    ]
    # Several features of a may pick the same feature of b: keep only the closest one.
    best_match_for_b: dict[int, cv2.DMatch] = {}
    for candidate in unambiguous:
        current = best_match_for_b.get(candidate.trainIdx)
        if current is None or candidate.distance < current.distance:
            best_match_for_b[candidate.trainIdx] = candidate
    # OpenCV's names: queryIdx indexes descriptors_a, trainIdx indexes descriptors_b
    indices_a = np.array([kept.queryIdx for kept in best_match_for_b.values()], int)
    indices_b = np.array([kept.trainIdx for kept in best_match_for_b.values()], int)
    return indices_a, indices_b


def solve_pnp(
    world_points: np.ndarray,
    pixels: np.ndarray,
    intrinsics: Intrinsics,
    max_reprojection_px: float,
    min_inliers: int,
    world_to_camera_guess: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Camera pose (world -> camera) that projects the 3D world_points onto `pixels`.

    RANSAC: solve from many small random subsets, keep the pose that most matches agree with
    (within max_reprojection_px), so wrong matches are ignored; then refine on the agreeing
    matches (Levenberg-Marquardt). A guess (e.g. constant velocity) is used as the starting
    pose. Returns (world_to_camera or None, indices of the inliers).

    OpenCV's RANSAC makes its own random generator with a fixed seed on every call, so the
    same matches always give the same subsets. With `rng`, the matches are shuffled first:
    the subsets then depend on the seed. Inlier indices are mapped back to the original
    order and sorted, so the refinement sees the matches in the same order as without rng.
    """
    failure = (None, np.zeros(0, int))
    if len(world_points) < max(min_inliers, 6):  # too few matches to trust any pose
        return failure
    # Order in which RANSAC sees the matches: natural order, or shuffled with the seed.
    order = np.arange(len(world_points)) if rng is None else rng.permutation(len(world_points))
    camera_matrix = intrinsics.matrix()  # 3x3 K
    # OpenCV describes a pose as a rotation vector (axis * angle) plus a translation.
    guess_arguments = {}
    if world_to_camera_guess is not None:
        rotation_vector_guess = cv2.Rodrigues(world_to_camera_guess[:3, :3])[0]
        guess_arguments = {
            "rvec": rotation_vector_guess,
            "tvec": world_to_camera_guess[:3, 3:].copy(),
            "useExtrinsicGuess": True,
        }
    # 1. RANSAC: which matches agree on one pose (the inliers)?
    found, rotation_vector, translation_vector, inlier_rows = cv2.solvePnPRansac(
        world_points[order], pixels[order], camera_matrix, None, iterationsCount=100,
        reprojectionError=max_reprojection_px, confidence=0.999, **guess_arguments,
    )  # fmt: skip
    if not found or inlier_rows is None or len(inlier_rows) < min_inliers:
        return failure
    # OpenCV returns an (N, 1) column of rows in the shuffled order: map them back to the
    # caller's indices, ascending (OpenCV already returns them ascending, so without rng
    # this changes nothing).
    inlier_indices = np.sort(order[inlier_rows[:, 0]])
    # 2. Refine the pose on the inliers only (minimizes their reprojection error).
    rotation_vector, translation_vector = cv2.solvePnPRefineLM(
        world_points[inlier_indices], pixels[inlier_indices], camera_matrix, None,
        rotation_vector, translation_vector,
    )  # fmt: skip
    # back to a 4x4 matrix
    world_to_camera = np.eye(4)
    world_to_camera[:3, :3] = cv2.Rodrigues(rotation_vector)[0]
    world_to_camera[:3, 3] = translation_vector.ravel()
    return world_to_camera, inlier_indices


def hamming_distances(descriptors_a: np.ndarray, descriptors_b: np.ndarray) -> np.ndarray:
    """(Na, Nb) table of differing bits between every pair of descriptors."""
    # Unpack the 32 bytes into 256 bits (0/1). Two bits differ when one is 1 and the other 0;
    # counting those for all pairs at once is two matrix products.
    bits_a = np.unpackbits(descriptors_a, axis=1).astype(np.float32)
    bits_b = np.unpackbits(descriptors_b, axis=1).astype(np.float32)
    return bits_a @ (1 - bits_b).T + (1 - bits_a) @ bits_b.T


def disparity_variance(
    features: Features, focal_times_baseline: float, depth_noise: tuple[float, float]
) -> np.ndarray:
    """Explicit depth model (ba.depth_model = explicit): variance of each feature's disparity.

    The sensor's depth noise is sigma_z = a + b * depth^2 (a, b = depth_noise; it grows with
    the square of the distance on Kinect-type sensors). Disparity is fx * b / depth, so a depth
    error dz changes it by fx * b * dz / depth^2: sigma_disparity = fx * b * sigma_z / depth^2.
    The virtual baseline b appears in both the disparity and its sigma, so it cancels in the
    weighted error: the result no longer depends on it. Features without depth: infinite
    (they have no disparity measurement)."""
    depth = features.depth
    has_depth = depth > 0
    safe_depth = np.where(has_depth, depth, 1.0)
    depth_sigma = depth_noise[0] + depth_noise[1] * safe_depth**2
    sigma = focal_times_baseline * depth_sigma / safe_depth**2
    return np.where(has_depth, sigma**2, np.inf)


def stereo_residuals(
    world_to_camera: np.ndarray,
    world_points: np.ndarray,
    features: Features,
    intrinsics: Intrinsics,
    baseline: float,
    pyramid_scale: float,
    depth_noise: tuple[float, float] | None = None,
    pixel_scale: float = 1.0,
):
    """The bundle adjustment measurement of each matched feature at a pose, map points fixed.

    Each feature's depth is written as a virtual second camera `baseline` to the right:
    u_R = u - fx * b / d. Residual = predicted (u, v, u_R) minus measured, in pixels; features
    without depth keep only (u, v). Returns (camera points, residuals (N, 3), squared error in
    noise units (N,), behind (N,) = point at or behind the camera: its residual is meaningless).
    Used by refine_pose_with_depth and by the check of shared old points (tracker).

    Noise. Pixel noise: pixel_scale * pyramid_scale^level (coarser pyramid levels are less
    precise). Depth, with depth_noise None (ba.depth_model = virtual): the same pixel noise on
    u_R, so the depth noise this implies grows with depth^2 at a size set by the baseline.
    With depth_noise = (a, b) (explicit): the disparity u - u_R gets its own noise from
    sigma_z = a + b * depth^2 (disparity_variance), independent of u and v; the squared error
    is then (r_u^2 + r_v^2) / pixel variance + (r_u - r_uR)^2 / disparity variance.
    """
    focal_x, focal_y = intrinsics.fx, intrinsics.fy
    centre_x, centre_y = intrinsics.cx, intrinsics.cy
    # A point at depth d appears focal_times_baseline / d pixels further left in the
    # virtual right camera (its disparity).
    focal_times_baseline = focal_x * baseline
    has_depth = features.depth > 0
    # What was measured for each feature: (u, v) in the image and u_R in the virtual camera.
    measured_u_v_right = np.stack(
        [
            features.pixels[:, 0],
            features.pixels[:, 1],
            features.pixels[:, 0] - focal_times_baseline / np.where(has_depth, features.depth, 1),
        ],
        1,
    )
    # Features found on coarser pyramid levels are located less precisely.
    noise_variance = (pyramid_scale ** features.pyramid_level.astype(float)) ** 2 * pixel_scale**2
    # Where the map points are in the camera (x, y, z: camera axes, z = depth).
    camera_points = world_points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    x, y, z = camera_points.T
    behind = z <= 1e-6
    z = np.where(behind, 1.0, z)  # only so the division below is defined; flagged in `behind`
    residuals = (
        np.stack(
            [
                focal_x * x / z + centre_x,
                focal_y * y / z + centre_y,
                focal_x * x / z + centre_x - focal_times_baseline / z,
            ],
            1,
        )
        - measured_u_v_right
    )
    residuals[~has_depth, 2] = 0.0  # no u_R measurement
    if depth_noise is None:  # virtual model: the same pixel noise on u, v and u_R
        squared_error = (residuals**2).sum(1) / noise_variance
    else:  # explicit model: pixel noise on u, v; the sensor's depth noise on the disparity
        disparity_error = residuals[:, 0] - residuals[:, 2]  # predicted - measured u - u_R
        squared_error = (residuals[:, 0] ** 2 + residuals[:, 1] ** 2) / noise_variance + np.where(
            has_depth,
            disparity_error**2
            / disparity_variance(features, focal_times_baseline, depth_noise),
            0.0,
        )
    return camera_points, residuals, squared_error, behind


def refine_pose_with_depth(
    world_to_camera: np.ndarray,
    world_points: np.ndarray,
    features: Features,
    intrinsics: Intrinsics,
    baseline: float,
    pyramid_scale: float,
    huber_threshold_squared: float,
    iterations: int = 5,
    depth_noise: tuple[float, float] | None = None,
    pixel_scale: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Pose-only refinement with the same measurement as bundle adjustment, map points fixed.

    RANSAC's pose only uses pixel positions. Here each matched feature also contributes its
    depth, as a virtual second camera `baseline` to the right: u_R = u - fx * b / d.
    Residual per feature: predicted (u, v, u_R) minus measured, in units of its noise
    pyramid_scale^level; Huber beyond sqrt(huber_threshold_squared) noise units. Gauss-Newton
    on the 6 pose numbers: a small turn w and shift t applied as X_c -> X_c + w x X_c + t,
    i.e. dX_c = [-[X_c]x | I] (w, t). Features without depth keep only their (u, v) rows.

    A step is kept only if it doesn't raise the robust cost (otherwise it is halved, up to 3
    times). Returns (world_to_camera, number of rejected step lengths).

    depth_noise, pixel_scale: the noise model, as in stereo_residuals. With depth_noise set, the
    third measurement is the disparity u - u_R (residual r_u - r_uR) with its own variance.
    """
    focal_x, focal_y = intrinsics.fx, intrinsics.fy
    # A point at depth d appears focal_times_baseline / d pixels further left in the
    # virtual right camera (its disparity).
    focal_times_baseline = focal_x * baseline
    has_depth = features.depth > 0
    # Features found on coarser pyramid levels are located less precisely.
    noise_variance = (pyramid_scale ** features.pyramid_level.astype(float)) ** 2 * pixel_scale**2
    if depth_noise is not None:  # explicit model: each row's variance (u, v, disparity)
        row_variance = np.stack(
            [
                noise_variance,
                noise_variance,
                disparity_variance(features, focal_times_baseline, depth_noise),
            ],
            1,
        )

    def robust_residuals(world_to_camera_estimate: np.ndarray):
        """Camera points, residuals and robust cost at a pose; None if a point is behind it."""
        camera_points, residuals, squared_error, behind = stereo_residuals(
            world_to_camera_estimate, world_points, features, intrinsics, baseline,
            pyramid_scale, depth_noise, pixel_scale,
        )  # fmt: skip
        if np.any(behind):  # a point behind the camera: this pose is wrong
            return None
        # Robust cost: the sum the Huber weights below minimise. Each feature's squared error
        # s (in noise units) counts fully up to the threshold c, and as 2 sqrt(c s) - c beyond
        # it (grows like the error, not its square, so wrong matches count less).
        cost = np.where(
            squared_error <= huber_threshold_squared,
            squared_error,
            2 * np.sqrt(huber_threshold_squared * squared_error) - huber_threshold_squared,
        ).sum()
        return camera_points, residuals, squared_error, float(cost)

    def apply_update(world_to_camera_estimate: np.ndarray, pose_update: np.ndarray):
        """Rotate the camera by the small turn pose_update[:3], then shift it by [3:]."""
        update_rotation = cv2.Rodrigues(pose_update[:3])[0]
        updated = np.eye(4)
        updated[:3, :3] = update_rotation @ world_to_camera_estimate[:3, :3]
        updated[:3, 3] = update_rotation @ world_to_camera_estimate[:3, 3] + pose_update[3:]
        return updated

    world_to_camera_estimate = world_to_camera.copy()
    rejected_steps = 0
    current = robust_residuals(world_to_camera_estimate)
    if current is None:  # RANSAC's pose already puts a point behind the camera: keep it
        return world_to_camera_estimate, rejected_steps
    for _ in range(iterations):
        camera_points, residuals, squared_error, cost = current
        x, y, z = camera_points.T
        # How (u, v, u_R) change when the camera point moves: d(u, v, u_R) / d camera point
        projection_jacobian = np.zeros((len(z), 3, 3))
        projection_jacobian[:, 0, 0] = focal_x / z
        projection_jacobian[:, 0, 2] = -focal_x * x / z**2
        projection_jacobian[:, 1, 1] = focal_y / z
        projection_jacobian[:, 1, 2] = -focal_y * y / z**2
        projection_jacobian[:, 2, 0] = focal_x / z
        projection_jacobian[:, 2, 2] = -(focal_x * x - focal_times_baseline) / z**2
        projection_jacobian[~has_depth, 2] = 0.0  # no u_R measurement
        # How the camera point moves for a small turn (first 3) and shift (last 3) of the
        # camera: d camera point / d (turn, shift) = [-[X_c]x | I]
        motion_jacobian = np.zeros((len(z), 3, 6))
        motion_jacobian[:, 0, 1], motion_jacobian[:, 0, 2], motion_jacobian[:, 1, 0] = z, -y, -z
        motion_jacobian[:, 1, 2], motion_jacobian[:, 2, 0], motion_jacobian[:, 2, 1] = x, y, -x
        motion_jacobian[:, :, 3:] = np.eye(3)
        jacobian = projection_jacobian @ motion_jacobian  # d residual / d (turn, shift)

        # Weights: 1 / noise variance, reduced for large errors (Huber) so that a few wrong
        # matches can't pull the pose.
        huber_weights = (
            np.where(
                squared_error <= huber_threshold_squared,
                1.0,
                np.sqrt(huber_threshold_squared / np.maximum(squared_error, 1e-12)),
            )
            / noise_variance
        )
        # Gauss-Newton: solve the weighted 6x6 normal equations for the update.
        if depth_noise is None:  # virtual model: one weight for all three rows of a feature
            hessian = np.einsum("n,nij,nik->jk", huber_weights, jacobian, jacobian)
            gradient = np.einsum("n,nij,ni->j", huber_weights, jacobian, residuals)
        else:
            # explicit model: rows (u, v, disparity = u - u_R), each with its own variance;
            # rows of features without depth get weight 0 (infinite variance)
            rows = jacobian.copy()
            rows[:, 2, :] = jacobian[:, 0, :] - jacobian[:, 2, :]
            row_residuals = residuals.copy()
            row_residuals[:, 2] = residuals[:, 0] - residuals[:, 2]
            row_weights = (huber_weights * noise_variance)[:, None] / row_variance
            hessian = np.einsum("nr,nri,nrj->ij", row_weights, rows, rows)
            gradient = np.einsum("nr,nri,nr->i", row_weights, rows, row_residuals)
        pose_update = -np.linalg.solve(hessian + 1e-9 * np.eye(6), gradient)  # (turn, shift)

        # Gauss-Newton treats the error as a bowl and jumps to its bottom; where that picture
        # is poor the jump can land higher. Keep a step only if the cost did not rise (a
        # relative 1e-10 allows for rounding) and no point went behind the camera; otherwise
        # halve it, up to 3 times. If no length works, stop at the last good pose.
        accepted = None
        for _ in range(4):  # the full step, then 1/2, 1/4, 1/8
            candidate_pose = apply_update(world_to_camera_estimate, pose_update)
            candidate = robust_residuals(candidate_pose)
            if candidate is not None and candidate[3] <= cost * (1 + 1e-10):
                accepted = candidate_pose, candidate
                break
            rejected_steps += 1
            pose_update = pose_update / 2
        if accepted is None:
            break
        world_to_camera_estimate, current = accepted
        if np.linalg.norm(pose_update) < 1e-9:  # converged
            break
    return world_to_camera_estimate, rejected_steps


def pose_change(pose_a: np.ndarray, pose_b: np.ndarray) -> tuple[float, float]:
    """Distance (m) and rotation angle (deg) between two camera -> world poses."""
    a_to_b = np.linalg.inv(pose_a) @ pose_b  # pose b seen from camera a
    # The rotation angle from the trace of the rotation matrix: trace = 1 + 2 cos(angle).
    # Clipped because rounding can push the value just outside [-1, 1].
    cos_angle = np.clip((np.trace(a_to_b[:3, :3]) - 1) / 2, -1, 1)
    return float(np.linalg.norm(a_to_b[:3, 3])), float(np.degrees(np.arccos(cos_angle)))
