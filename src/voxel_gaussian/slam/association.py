"""Matching image features to map points by position first, and the pose solves that go with it.

Used by the share step at keyframes (Tracker._share_icp) and by per-frame tracking against the
local map (Tracker._track_projection). The idea in both: we know roughly where the camera is,
so we know where each map point must appear in the image. Only features close to that spot
are compared by descriptor, and the pose and the matches are improved in turns (like ICP):
match, correct the pose, match again in a smaller window.

  window_pairs    every (point, feature) pair within a radius in the image, found through a
                  grid of cells (cost grows with the number of nearby pairs, not points x
                  features)
  pair_bits       differing descriptor bits per pair (XOR, then count the 1 bits)
  choose_pairs    one score per pair (bits + pixels), mutual best only, near-ties handled
  joint_refine    pose from the feature matches AND the voxel-map surface together (the joint
                  solve, share.joint_voxel)
"""

import cv2
import numpy as np
import torch

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.slam.features import disparity_variance, stereo_residuals
from voxel_gaussian.slam.schema import Features
from voxel_gaussian.tsdf.lookup import sample

# bits set in each byte value 0..255: counts differing descriptor bits after an XOR
POPCOUNT = np.array([bin(value).count("1") for value in range(256)], np.uint8)


def project(world_points: np.ndarray, world_to_camera: np.ndarray, intrinsics: Intrinsics):
    """(N, 3) world points -> (N, 2) pixels and (N,) depths in that camera (depth <= 0:
    behind it; its pixel is meaningless)."""
    camera_points = world_points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = camera_points[:, 2]
    safe_depth = np.where(depth > 1e-6, depth, 1.0)
    pixels = np.stack(
        [
            intrinsics.fx * camera_points[:, 0] / safe_depth + intrinsics.cx,
            intrinsics.fy * camera_points[:, 1] / safe_depth + intrinsics.cy,
        ],
        1,
    )
    return pixels, depth


def window_pairs(point_pixels: np.ndarray, feature_pixels: np.ndarray, radius: float):
    """Every (point, feature) pair less than `radius` pixels apart.

    Features are put into square cells of side `radius`; a point can only be that close to
    features in its own cell or the 8 around it. Returns (point index, feature index,
    distance) arrays."""
    empty = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if len(point_pixels) == 0 or len(feature_pixels) == 0:
        return empty
    columns = 1 << 16  # cell (x, y) -> one number x * columns + y; offset keeps them positive

    def cell_key(cells: np.ndarray) -> np.ndarray:
        return (cells[:, 0] + 1024) * columns + (cells[:, 1] + 1024)

    feature_cells = np.floor(feature_pixels / radius).astype(np.int64)
    feature_order = np.argsort(cell_key(feature_cells), kind="stable")
    sorted_keys = cell_key(feature_cells)[feature_order]
    point_cells = np.floor(point_pixels / radius).astype(np.int64)
    point_list, feature_list = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            keys = cell_key(point_cells + np.array([dx, dy]))
            first = np.searchsorted(sorted_keys, keys, "left")
            last = np.searchsorted(sorted_keys, keys, "right")
            counts = last - first
            total = int(counts.sum())
            if total == 0:
                continue
            # expand each point's range of features: [first, last) as one flat index list
            starts = np.repeat(first, counts)
            within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
            point_list.append(np.repeat(np.arange(len(point_pixels)), counts))
            feature_list.append(feature_order[starts + within])
    if not point_list:
        return empty
    point_index = np.concatenate(point_list)
    feature_index = np.concatenate(feature_list)
    distance = np.linalg.norm(point_pixels[point_index] - feature_pixels[feature_index], axis=1)
    close = distance < radius
    return point_index[close], feature_index[close], distance[close]


def radius_pairs(positions: np.ndarray, radius: float):
    """Every pair (i, j), i < j, of 3D points less than `radius` apart, with the distance.

    Same idea as window_pairs, in 3D: points go into cubes of side `radius`; a close pair is
    in the same cube or in two touching ones (27 per point, counted once each way)."""
    empty = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if len(positions) < 2:
        return empty
    # cube (x, y, z) -> one number: 16 bits per axis (+-32768 cubes, about +-1 km at 3 cm),
    # offset to keep them positive; 48 bits in all, well inside int64
    offset, size = 1 << 15, 1 << 16

    def cube_key(cubes: np.ndarray) -> np.ndarray:
        shifted = cubes + offset
        return (shifted[:, 0] * size + shifted[:, 1]) * size + shifted[:, 2]

    cubes = np.floor(positions / radius).astype(np.int64)
    order = np.argsort(cube_key(cubes), kind="stable")
    sorted_keys = cube_key(cubes)[order]
    first_list, second_list = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                keys = cube_key(cubes + np.array([dx, dy, dz]))
                first = np.searchsorted(sorted_keys, keys, "left")
                last = np.searchsorted(sorted_keys, keys, "right")
                counts = last - first
                total = int(counts.sum())
                if total == 0:
                    continue
                starts = np.repeat(first, counts)
                within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
                first_list.append(np.repeat(np.arange(len(positions)), counts))
                second_list.append(order[starts + within])
    point_a = np.concatenate(first_list)
    point_b = np.concatenate(second_list)
    once = point_a < point_b  # each pair once, and no point with itself
    point_a, point_b = point_a[once], point_b[once]
    distance = np.linalg.norm(positions[point_a] - positions[point_b], axis=1)
    close = distance < radius
    return point_a[close], point_b[close], distance[close]


def pair_bits(descriptors_a: np.ndarray, descriptors_b: np.ndarray) -> np.ndarray:
    """Differing bits between descriptors_a[k] and descriptors_b[k], for each k."""
    return POPCOUNT[np.bitwise_xor(descriptors_a, descriptors_b)].sum(1).astype(float)


def choose_pairs(
    pair_point: np.ndarray,
    pair_feature: np.ndarray,
    score: np.ndarray,
    point_positions: np.ndarray,
    tie_margin: float,
    duplicate_distance: float,
):
    """Keep the pairs that are each other's best (lowest score) on both sides.

    If the feature's runner-up point scores within tie_margin, the choice is unsure: when the
    two tied points are within duplicate_distance of each other in the map, they are one
    corner stored twice, so the best is kept and the two are reported as duplicates;
    otherwise the pair is dropped (two different corners that look alike).
    Returns (kept pair indices, duplicate point-index pairs, counts dict)."""
    counts = {"not_mutual": 0, "ties_duplicate": 0, "ties_skipped": 0}
    if len(score) == 0:
        return np.zeros(0, int), [], counts
    # best pair of each point
    order = np.lexsort((score, pair_point))
    first_of_point = order[np.r_[True, pair_point[order][1:] != pair_point[order][:-1]]]
    best_of_point = np.full(pair_point.max() + 1, -1)
    best_of_point[pair_point[first_of_point]] = first_of_point
    # best and runner-up pair of each feature
    order = np.lexsort((score, pair_feature))
    starts = np.flatnonzero(np.r_[True, pair_feature[order][1:] != pair_feature[order][:-1]])
    ends = np.r_[starts[1:], len(order)]
    kept, duplicates = [], []
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        best = int(order[start])
        point = int(pair_point[best])
        if best_of_point[point] != best:  # this feature is not the point's best feature
            counts["not_mutual"] += 1
            continue
        if end - start > 1:
            runner_up = int(order[start + 1])
            if score[runner_up] - score[best] < tie_margin:
                other = int(pair_point[runner_up])
                apart = np.linalg.norm(point_positions[point] - point_positions[other])
                if apart >= duplicate_distance:
                    counts["ties_skipped"] += 1
                    continue
                counts["ties_duplicate"] += 1
                duplicates.append((point, other))
        kept.append(best)
    return np.array(kept, int), duplicates, counts


def joint_refine(
    world_to_camera: np.ndarray,
    world_points: np.ndarray,
    features: Features,
    intrinsics: Intrinsics,
    baseline: float,
    pyramid_scale: float,
    huber_threshold_squared: float,
    volume,
    scan_points: np.ndarray,
    min_weight: float,
    surface_sigma: float,
    surface_huber: float,
    iterations: int = 5,
    depth_noise: tuple[float, float] | None = None,
    pixel_scale: float = 1.0,
) -> np.ndarray:
    """Pose (world -> camera) that fits the feature matches AND the voxel-map surface.

    Two kinds of measurement pull on the same 6 pose numbers:
      - features: predicted minus measured (u, v, u_R), in units of pixel noise (the same
        measurement as refine_pose_with_depth and bundle adjustment);
      - surface: the depth scan's points (camera frame) moved into the world should lie on
        the map's surface; the voxel map gives each point's gap to it and the surface
        normal, no nearest-point search. Gap in units of surface_sigma (m).
    Both use Huber weights (large errors count linearly). Gauss-Newton on a small turn w and
    shift t of the camera, X_c -> X_c + w x X_c + t. For a scan point q (camera frame) the
    world point moves by -R^T (w x q + t), so its gap changes by (n_c x q) . w - n_c . t,
    with n_c the normal turned into the camera frame. A step is kept only if the total
    robust cost does not rise (else halved, up to 3 times), as in refine_pose_with_depth.
    """
    device = volume.device
    scan = torch.as_tensor(scan_points, dtype=torch.float32, device=device)
    focal_x, focal_y = intrinsics.fx, intrinsics.fy
    focal_times_baseline = focal_x * baseline
    has_depth = features.depth > 0
    noise_variance = (pyramid_scale ** features.pyramid_level.astype(float)) ** 2 * pixel_scale**2
    # per-row variances (u, v, third row): virtual model u_R, explicit model the disparity
    if depth_noise is None:
        row_variance = np.stack([noise_variance] * 3, 1)
    else:
        row_variance = np.stack(
            [
                noise_variance,
                noise_variance,
                disparity_variance(features, focal_times_baseline, depth_noise),
            ],
            1,
        )

    def huber(squared: np.ndarray, threshold_squared: float):
        """(robust cost per item, weight per item) for squared errors in noise units."""
        cost = np.where(
            squared <= threshold_squared,
            squared,
            2 * np.sqrt(threshold_squared * squared) - threshold_squared,
        )
        weight = np.where(
            squared <= threshold_squared,
            1.0,
            np.sqrt(threshold_squared / np.maximum(squared, 1e-12)),
        )
        return cost, weight

    def evaluate(pose: np.ndarray):
        """Everything Gauss-Newton needs at a pose; None if a matched point is behind it."""
        camera_points, residuals, squared_error, behind = stereo_residuals(
            pose, world_points, features, intrinsics, baseline, pyramid_scale,
            depth_noise, pixel_scale,
        )  # fmt: skip
        if np.any(behind):
            return None
        feature_cost, feature_weight = huber(squared_error, huber_threshold_squared)
        camera_to_world = np.linalg.inv(pose)
        rotation = torch.as_tensor(camera_to_world[:3, :3], dtype=torch.float32, device=device)
        translation = torch.as_tensor(camera_to_world[:3, 3], dtype=torch.float32, device=device)
        gap, normal, on_surface = sample(volume, scan @ rotation.T + translation, min_weight)
        gaps = gap[on_surface].cpu().double().numpy() / surface_sigma
        normals_world = normal[on_surface].cpu().double().numpy()
        scan_used = scan_points[on_surface.cpu().numpy()]
        surface_cost, surface_weight = huber(gaps**2, (surface_huber / surface_sigma) ** 2)
        total = float(feature_cost.sum() + surface_cost.sum())
        return (camera_points, residuals, feature_weight, gaps, normals_world, scan_used,
                surface_weight, total)  # fmt: skip

    current = evaluate(world_to_camera)
    if current is None:
        return world_to_camera
    pose = world_to_camera.copy()
    for _ in range(iterations):
        (camera_points, residuals, feature_weight, gaps, normals_world, scan_used,
         surface_weight, total) = current  # fmt: skip
        # --- feature part: d(u, v, u_R) / d camera point, then / d (turn, shift)
        x, y, z = camera_points.T
        projection_jacobian = np.zeros((len(z), 3, 3))
        projection_jacobian[:, 0, 0] = focal_x / z
        projection_jacobian[:, 0, 2] = -focal_x * x / z**2
        projection_jacobian[:, 1, 1] = focal_y / z
        projection_jacobian[:, 1, 2] = -focal_y * y / z**2
        projection_jacobian[:, 2, 0] = focal_x / z
        projection_jacobian[:, 2, 2] = -(focal_x * x - focal_times_baseline) / z**2
        projection_jacobian[~has_depth, 2] = 0.0
        motion_jacobian = np.zeros((len(z), 3, 6))
        motion_jacobian[:, 0, 1], motion_jacobian[:, 0, 2], motion_jacobian[:, 1, 0] = z, -y, -z
        motion_jacobian[:, 1, 2], motion_jacobian[:, 2, 0], motion_jacobian[:, 2, 1] = x, y, -x
        motion_jacobian[:, :, 3:] = np.eye(3)
        jacobian = projection_jacobian @ motion_jacobian
        rows, row_residuals = jacobian, residuals
        if depth_noise is not None:  # explicit model: third row is the disparity u - u_R
            rows, row_residuals = jacobian.copy(), residuals.copy()
            rows[:, 2, :] = jacobian[:, 0, :] - jacobian[:, 2, :]
            row_residuals[:, 2] = residuals[:, 0] - residuals[:, 2]
        row_weights = feature_weight[:, None] / row_variance
        hessian = np.einsum("nr,nri,nrj->ij", row_weights, rows, rows)
        gradient = np.einsum("nr,nri,nr->i", row_weights, rows, row_residuals)
        # --- surface part: gap change per (turn, shift), in units of surface_sigma
        normals_camera = normals_world @ pose[:3, :3].T  # world -> camera rotation
        surface_jacobian = (
            np.hstack([np.cross(normals_camera, scan_used), -normals_camera]) / surface_sigma
        )
        hessian += (surface_jacobian * surface_weight[:, None]).T @ surface_jacobian
        gradient += (surface_jacobian * surface_weight[:, None]).T @ gaps
        step = -np.linalg.solve(hessian + 1e-9 * np.eye(6), gradient)

        accepted = None
        for _ in range(4):  # the full step, then 1/2, 1/4, 1/8
            turn = cv2.Rodrigues(step[:3])[0]
            candidate_pose = np.eye(4)
            candidate_pose[:3, :3] = turn @ pose[:3, :3]
            candidate_pose[:3, 3] = turn @ pose[:3, 3] + step[3:]
            candidate = evaluate(candidate_pose)
            if candidate is not None and candidate[7] <= total * (1 + 1e-10):
                accepted = candidate_pose, candidate
                break
            step = step / 2
        if accepted is None:
            break
        pose, current = accepted
        if np.linalg.norm(step) < 1e-9:
            break
    return pose
