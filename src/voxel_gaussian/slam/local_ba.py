"""Local bundle adjustment with GTSAM: correct the newest keyframes and their points together.

Variables: the poses of a window of keyframes (the new one + those sharing the most map
points with it) and the positions of all points they see. Every measurement is a "spring";
the solver finds the poses and points with the lowest total spring energy:

1. Point sightings (bundle adjustment proper). Keyframe i saw point j at pixel (u, v) with
   depth d. Depth is written as a second, virtual camera a baseline b to the right, where the
   point would appear at u_R = u - fx * b / d. The spring is the gap between (u, u_R, v) and
   where point j projects from pose i, in pixels, with noise 1.2^level (coarser levels are less
   precise). Huber loss: beyond sqrt(chi2) noise units it grows linearly, so a few wrong
   matches can't pull everything. Disparity noise of 1 px means depth noise ~ d^2 / (fx b),
   so far points weigh less, like a real depth sensor.

2. Dense keyframe-to-keyframe links (from Open3D). The measured relative pose between
   consecutive keyframes, with a 6-direction stiffness: Open3D's information matrix. It counts
   every pixel as independent (far too stiff), so we keep its shape (which directions were
   pinned) and rescale it so a typical translation error is `dense_link_sigma`. Open3D
   measures the error in the older keyframe's frame, GTSAM in the newer one's: the frame
   change is info_gtsam = Ad^T info Ad, with Ad = the relative pose's adjoint (AdjointMap).

3. Anchors: keyframes outside the window that also see these points are held fixed (stiff
   priors), and so is keyframe 0. Without anchors the whole window could slide.

Solve (Levenberg-Marquardt = damped Gauss-Newton), drop sightings whose error is above chi2
(95% limit for 3 numbers: 7.815), solve again, write poses and points back into the map.
"""

import time

import gtsam
import numpy as np
from gtsam.symbol_shorthand import L as point_key
from gtsam.symbol_shorthand import X as pose_key

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.common.config import LocalBAConfig
from voxel_gaussian.slam.keyframe import Map
from voxel_gaussian.slam.schema import Keyframe
from voxel_gaussian.slam.timing import StageTimer

# Noise of an anchor (a keyframe held fixed): 1e-6 in every direction, i.e. a spring so stiff
# the solver effectively can't move that pose.
FIXED_POSE_NOISE = gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)
# ba.depth_check: what is summed per distance band (count, then squared errors and sigmas)
DEPTH_CHECK_SUMS = ["count", "depth_error2", "depth_sigma2", "pixel_error2", "pixel_sigma2"]


def _symmetric_with_floor(information: np.ndarray) -> np.ndarray:
    """Make an information matrix exactly symmetric, with a tiny floor on every direction."""
    # Rounding (and the A^T info A products) can leave it very slightly asymmetric, while an
    # information matrix must be symmetric. The floor (a millionth of the average stiffness)
    # keeps a direction the alignment didn't constrain at all from having zero stiffness,
    # which would make the matrix impossible to invert.
    return 0.5 * (information + information.T) + 1e-6 * np.mean(np.diag(information)) * np.eye(6)


class LocalBA:
    """Local bundle adjustment (GTSAM) over the newest keyframes, their points and links."""

    def __init__(
        self,
        intrinsics: Intrinsics,
        config: LocalBAConfig,
        scale_factor: float,
        timer: StageTimer | None = None,
    ):
        self.config = config
        self.timer = timer or StageTimer()  # stages "keyframe.ba.*" (see timing.py)
        self.intrinsics = intrinsics
        # ba.depth_check: per distance band, sums of squared errors (see _depth_check)
        self.depth_bands = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]
        self.depth_sums = [dict.fromkeys(DEPTH_CHECK_SUMS, 0.0) for _ in self.depth_bands]
        # The virtual stereo camera: the real camera plus a second one `baseline` metres to the
        # right. GTSAM's stereo factors use it to turn depth into a second pixel (u_R).
        self.stereo_calibration = gtsam.Cal3_S2Stereo(
            intrinsics.fx, intrinsics.fy, 0.0, intrinsics.cx, intrinsics.cy, config.baseline
        )
        # fx * b: divide by depth to get the disparity u - u_R, in pixels.
        self.focal_times_baseline = intrinsics.fx * config.baseline
        # ORB pyramid scale (1.2): each level down the pyramid, the image is this much smaller.
        self.scale_factor = scale_factor
        # Huber loss: quadratic up to sqrt(chi2) noise units, linear beyond, so outliers pull less.
        self.huber = gtsam.noiseModel.mEstimator.Huber.Create(np.sqrt(config.chi2))
        self.noise_by_level: dict[int, object] = {}  # robust noise model per pyramid level
        # The dense-link factors of the last graph built, kept to report how well they fit.
        self._link_factors: list = []

    def pixel_sigma(self, pyramid_level: int) -> float:
        """Pixel noise of a feature found at a pyramid level (scale_factor^level)."""
        # A feature found on a smaller image covers more original pixels, so it is less precise.
        return self.scale_factor**pyramid_level * self.config.pixel_sigma_scale

    def _sighting_noise(self, pyramid_level: int):
        """Robust (Huber) 3D stereo noise model for a pyramid level, cached."""
        # There are only a handful of levels but thousands of sightings: build each model once.
        if pyramid_level not in self.noise_by_level:
            # Same noise on all three measured numbers (u, u_R, v) ...
            gaussian = gtsam.noiseModel.Isotropic.Sigma(3, self.pixel_sigma(pyramid_level))
            # ... wrapped in the Huber loss so wrong matches can't dominate.
            self.noise_by_level[pyramid_level] = gtsam.noiseModel.Robust.Create(
                self.huber, gaussian
            )
        return self.noise_by_level[pyramid_level]

    def depth_sigma(self, depth: float) -> float:
        """ba.depth_model = explicit: the sensor's depth noise at a depth, m."""
        return self.config.depth_sigma + self.config.depth_sigma_quad * depth**2

    def _explicit_noise(self, pyramid_level: int, depth: float):
        """ba.depth_model = explicit: Huber noise model of one sighting, and its information.

        The measurement is (u_L, u_R, v) with u_R = u_L - fx b / depth. Independent noise on
        u, v (pixel sigma s_p) and depth (sigma_z) gives, for (u_L, u_R, v):
            var(u_L) = s_p^2,  var(v) = s_p^2,  var(u_R) = s_p^2 + s_d^2,  cov(u_L, u_R) = s_p^2
        with s_d = fx b sigma_z / depth^2 the disparity noise: u_R moves with u_L (same pixel)
        plus whatever the depth error adds. Example, fx b = 41 px (fx 517, b 0.08), s_p = 1:
        at 1 m with sigma_z 2 mm, s_d = 0.08 px; at 3 m with sigma_z 2.5 cm, s_d = 0.11 px.
        Returns (robust noise model, 3x3 information = inverse covariance, same order)."""
        pixel_variance = self.pixel_sigma(pyramid_level) ** 2
        disparity_sigma = self.focal_times_baseline * self.depth_sigma(depth) / depth**2
        covariance = np.array(
            [
                [pixel_variance, pixel_variance, 0.0],
                [pixel_variance, pixel_variance + disparity_sigma**2, 0.0],
                [0.0, 0.0, pixel_variance],
            ]
        )
        gaussian = gtsam.noiseModel.Gaussian.Covariance(covariance)
        return gtsam.noiseModel.Robust.Create(self.huber, gaussian), np.linalg.inv(covariance)

    def _link_noise(self, relative_pose: np.ndarray, information: np.ndarray):
        """Open3D's information matrix -> GTSAM noise model (rescaled, frame changed)."""
        # Both use the order (rotation x, y, z, translation x, y, z). Open3D adds 1 per matched
        # pixel to each translation diagonal entry, so their mean = number of matched pixels.
        matched_pixels = np.mean(np.diag(information)[3:])
        if matched_pixels <= 0:  # nothing matched: the link says nothing
            return None
        # Rescale: same shape, but a typical translation error is now dense_link_sigma.
        information = information / (matched_pixels * self.config.dense_link_sigma**2)
        # Change frame: Open3D's error is in the older keyframe's axes, GTSAM's in the newer's.
        adjoint = gtsam.Pose3(relative_pose).AdjointMap()
        information = adjoint.T @ information @ adjoint
        return gtsam.noiseModel.Gaussian.Information(_symmetric_with_floor(information))

    def _map_noise(self, map_link: dict):
        """Alignment to the voxel map -> GTSAM noise model for a pose prior.

        The ICP information is for a turn around the scan's centre c then a shift, in world
        axes; GTSAM's prior error is a turn + shift in the camera's own axes. Changing the
        pivot from c to the origin: shift_c = shift_0 - c x turn, i.e. A1 = [[I, 0], [-[c]x, I]];
        world axes -> camera axes: the pose's adjoint. info_gtsam = A^T info A, A = A1 Ad.
        Rescaled like the dense links: shape from ICP, overall stiffness from `sigma`.
        """
        information, pivot, sigma = map_link["information"], map_link["pivot"], map_link["sigma"]
        # Average translation stiffness: divided out below, like matched_pixels for the links.
        translation_stiffness = np.mean(np.diag(information)[3:])
        if translation_stiffness <= 0:  # the alignment pinned nothing
            return None
        information = information / (translation_stiffness * sigma**2)
        # A1: move the pivot from the scan's centre c to the origin. -[c]x is the matrix that
        # computes -(c x turn), the extra shift a turn around c adds compared to the origin.
        pivot_change = np.eye(6)
        pivot_change[3:, :3] = -np.array(
            [[0, -pivot[2], pivot[1]], [pivot[2], 0, -pivot[0]], [-pivot[1], pivot[0], 0]]
        )
        # A = A1 Ad: then world axes -> the camera's own axes.
        transform = pivot_change @ gtsam.Pose3(map_link["camera_to_world"]).AdjointMap()
        information = transform.T @ information @ transform
        return gtsam.noiseModel.Gaussian.Information(_symmetric_with_floor(information))

    def optimize(
        self,
        slam_map: Map,
        keyframe: Keyframe,
        include: list[int] = (),
        map_links: dict | None = None,
        hold_fixed: list[int] = (),
    ) -> dict:
        """Optimize keyframe, the old keyframes in `include` (revisited areas) and keyframe's
        most covisible neighbours, up to `window` keyframes in total. `map_links`: keyframe id ->
        alignment to the voxel map (a pull towards that pose, stiff where the surface pins it).
        `hold_fixed`: old keyframes a revisit tied this keyframe to (slam/revisit.py); they are
        anchors, never moved, and take no window slot, so the recent part is pulled onto them."""
        start_time = time.perf_counter()
        config, timer = self.config, self.timer

        with timer("keyframe.ba.window"):
            # 1. The window: the new keyframe, the old ones we came back to, then the keyframes
            # sharing the most points with it. Stop when the window is full, or when the
            # neighbours (sorted most shared first) share too few points to be worth including.
            window = [keyframe.id, *[i for i in include if i != keyframe.id]]
            for neighbour_id, shared_points in slam_map.covisible(keyframe):
                if len(window) >= config.window or shared_points < config.min_shared_points:
                    break
                if neighbour_id not in window and neighbour_id not in hold_fixed:
                    window.append(neighbour_id)

            # 2. The points: every map point seen by a keyframe of the window (-1 = no point).
            point_ids = sorted(
                {
                    int(point_id)
                    for keyframe_id in window
                    for point_id in slam_map.keyframes[keyframe_id].point_ids
                    if point_id >= 0
                }
            )

            # 3. The anchors. Keyframes outside the window that also see these points keep the
            # points (and through them the window) where the rest of the map has them.
            shared_count: dict[int, int] = {}  # other keyframes seeing these points: how many
            for point_id in point_ids:
                for keyframe_id in slam_map.points[point_id].sightings:
                    if keyframe_id not in window:
                        shared_count[keyframe_id] = shared_count.get(keyframe_id, 0) + 1
            # anchors: the keyframes outside the window sharing the most points (capped for speed)
            most_shared = sorted(shared_count, key=lambda keyframe_id: -shared_count[keyframe_id])
            fixed = sorted(most_shared[: config.max_fixed_keyframes])
            # the old keyframes of a revisit are anchors too (not counted in the cap)
            fixed = sorted(set(fixed) | set(hold_fixed))
            # Keyframe 0 defines the world frame, so it never moves. With no outside anchor, fix
            # the oldest keyframe of the window instead, otherwise the window could slide freely.
            if 0 in window or not fixed:  # anchor: keyframe 0, or else the oldest in the window
                fixed.append(0 if 0 in window else min(window))
            # The keyframes whose poses the solver may actually change.
            free = [keyframe_id for keyframe_id in window if keyframe_id not in fixed]
        if not free:  # everything is anchored: nothing to optimise
            return {}

        # Map alignments only matter for keyframes that can move.
        map_links = {
            keyframe_id: link
            for keyframe_id, link in (map_links or {}).items()
            if keyframe_id in free
        }

        # 4. Solve. If the first solve finds bad sightings or map alignments, remove them and
        # solve once more (the graph is rebuilt from the map without them).
        removed_sightings, dropped_map_links = 0, 0
        for _ in range(2):  # solve, drop outliers, solve again
            with timer("keyframe.ba.graph"):
                # Everything that becomes a pose variable: the window plus its anchors.
                members = sorted(set(window) | set(fixed))
                graph, initial_values, sightings = self._build(slam_map, members, fixed, point_ids)
                # Each map alignment pulls its keyframe towards the pose ICP found for it.
                map_factors = {}
                for keyframe_id, link in map_links.items():
                    noise = self._map_noise(link)
                    if noise is not None:
                        map_factors[keyframe_id] = gtsam.PriorFactorPose3(
                            pose_key(keyframe_id), gtsam.Pose3(link["camera_to_world"]), noise
                        )
                        graph.add(map_factors[keyframe_id])
            with timer("keyframe.ba.solve"):
                parameters = gtsam.LevenbergMarquardtParams()
                parameters.setMaxIterations(config.iterations)
                result = gtsam.LevenbergMarquardtOptimizer(
                    graph, initial_values, parameters
                ).optimize()
            with timer("keyframe.ba.outliers"):
                # Outlier sightings: error in noise units (squared) above chi2. unwhitenedError
                # is the raw pixel gap (no Huber), so it measures how wrong the sighting really is.
                outliers = []
                for factor, point_id, keyframe_id, pyramid_level, information in sightings:
                    error = factor.unwhitenedError(result)
                    if information is None:  # virtual model: the same noise on all three
                        # (computed exactly as before the explicit model existed)
                        scaled = error / self.pixel_sigma(pyramid_level)
                        squared = scaled @ scaled
                    else:  # explicit model: the sighting's own covariance
                        squared = error @ information @ error
                    if squared > config.chi2:
                        outliers.append((point_id, keyframe_id))
                for point_id, keyframe_id in outliers:
                    slam_map.forget(point_id, keyframe_id)
                removed_sightings += len(outliers)
                # forget deletes a point once nobody sees it: leave those out of the next solve.
                point_ids = [point_id for point_id in point_ids if point_id in slam_map.points]
                # a map alignment the rest disagrees with (95% limit for 6 numbers) is dropped
                # (GTSAM's error() is half the squared weighted error, hence the 2)
                rejected = [
                    keyframe_id
                    for keyframe_id, factor in map_factors.items()
                    if 2 * factor.error(result) > config.link_chi2
                ]
                for keyframe_id in rejected:
                    del map_links[keyframe_id]
                dropped_map_links += len(rejected)
            if not outliers and not rejected:  # nothing removed: a second solve would be the same
                break

        if config.depth_check:  # measurement only, outside the timed stages
            self._depth_check(slam_map, sightings, result)

        with timer("keyframe.ba.write_back"):
            # 5. Write the result back: new poses for the free keyframes, new point positions.
            for keyframe_id in free:
                slam_map.keyframes[keyframe_id].camera_to_world = result.atPose3(
                    pose_key(keyframe_id)
                ).matrix()
            for point_id in point_ids:
                slam_map.points[point_id].position = np.asarray(
                    result.atPoint3(point_key(point_id))
                ).ravel()

        # Statistics for the logs and results.yaml.
        # weighted error of each dense link: ~6 if dense_link_sigma is right
        link_chi2 = [2 * factor.error(result) for factor in self._link_factors]
        return {
            "window": len(free),  # keyframes optimised
            "fixed": len(fixed),  # anchors
            "points": len(point_ids),
            "removed": removed_sightings,  # outlier sightings forgotten
            "link_chi2": float(np.mean(link_chi2)) if link_chi2 else float("nan"),
            "map_links": len(map_links),  # map alignments used
            "map_dropped": dropped_map_links,  # map alignments rejected
            "moved": list(free),  # keyframes given new poses: the mapper checks only these
            "ms": (time.perf_counter() - start_time) * 1000,
        }

    def _depth_check(self, slam_map: Map, sightings: list, result) -> None:
        """Add this solve's errors to the per-distance sums (ba.depth_check).

        For every sighting still in the map after the last solve: predicted minus measured
        depth, and predicted minus measured pixel (u and v), next to the noise the model
        assumes. The model writes depth as a virtual pixel u_R = u - fx b / d with the pixel
        noise sigma_px, so it assumes a depth noise of sigma_px * d^2 / (fx b): small up close,
        growing with the square of the distance. A sighting is counted again by each solve that
        includes it, so the sums weigh long-lived sightings more.
        """
        intrinsics, focal_times_baseline = self.intrinsics, self.focal_times_baseline
        poses: dict[int, np.ndarray] = {}  # world -> camera per keyframe, read once
        for factor, point_id, keyframe_id, pyramid_level, _ in sightings:
            point = slam_map.points.get(point_id)
            if point is None or keyframe_id not in point.sightings:  # removed as an outlier
                continue
            if keyframe_id not in poses:
                poses[keyframe_id] = np.linalg.inv(result.atPose3(pose_key(keyframe_id)).matrix())
            world_to_camera = poses[keyframe_id]
            position = np.asarray(result.atPoint3(point_key(point_id))).ravel()
            x, y, z = world_to_camera[:3, :3] @ position + world_to_camera[:3, 3]
            if z <= 1e-6:
                continue
            measured = factor.measured()
            measured_depth = focal_times_baseline / (measured.uL() - measured.uR())
            band = next(
                (
                    k
                    for k, (low, high) in enumerate(self.depth_bands)
                    if low <= measured_depth < high
                ),
                None,
            )
            if band is None:
                continue
            pixel_sigma = self.pixel_sigma(pyramid_level)
            pixel_error = np.array(
                [
                    intrinsics.fx * x / z + intrinsics.cx - measured.uL(),
                    intrinsics.fy * y / z + intrinsics.cy - measured.v(),
                ]
            )
            sums = self.depth_sums[band]
            sums["count"] += 1
            sums["depth_error2"] += (z - measured_depth) ** 2
            if self.config.depth_model == "explicit":  # the sensor model's sigma_z
                assumed_depth_sigma = self.depth_sigma(measured_depth)
            else:  # what the virtual pixel u_R implies
                assumed_depth_sigma = pixel_sigma * measured_depth**2 / focal_times_baseline
            sums["depth_sigma2"] += assumed_depth_sigma**2
            sums["pixel_error2"] += float(pixel_error @ pixel_error) / 2  # per direction (u, v)
            sums["pixel_sigma2"] += pixel_sigma**2

    def depth_check_summary(self) -> dict:
        """Per distance band: sightings, RMS depth error and the RMS depth noise the model
        assumes (mm), RMS pixel error and the assumed pixel noise (px). For results.yaml."""
        summary = {}
        for (low, high), sums in zip(self.depth_bands, self.depth_sums, strict=True):
            count = sums["count"]
            if count == 0:
                continue
            summary[f"{low:.0f}-{high:.0f} m"] = {
                "sightings": int(count),
                "depth_rms_mm": float(np.sqrt(sums["depth_error2"] / count) * 1000),
                "depth_assumed_mm": float(np.sqrt(sums["depth_sigma2"] / count) * 1000),
                "pixel_rms_px": float(np.sqrt(sums["pixel_error2"] / count)),
                "pixel_assumed_px": float(np.sqrt(sums["pixel_sigma2"] / count)),
            }
        return summary

    def _build(
        self, slam_map: Map, keyframe_ids: list[int], fixed: list[int], point_ids: list[int]
    ):
        """Factor graph and initial values for the window: sightings, dense links, anchors.

        Returns (graph, initial_values, sightings); sightings are (factor, point id, keyframe
        id, pyramid level, information or None), used afterwards to find and drop outliers.
        """
        graph, initial_values, sightings = gtsam.NonlinearFactorGraph(), gtsam.Values(), []

        # Poses: start from the current map; anchors also get a stiff prior holding them there.
        for keyframe_id in keyframe_ids:
            pose = gtsam.Pose3(slam_map.keyframes[keyframe_id].camera_to_world)
            initial_values.insert(pose_key(keyframe_id), pose)
            if keyframe_id in fixed:
                graph.add(gtsam.PriorFactorPose3(pose_key(keyframe_id), pose, FIXED_POSE_NOISE))

        # Points: start from the current map, plus one stereo factor per sighting by a member.
        members = set(keyframe_ids)
        for point_id in point_ids:
            point = slam_map.points[point_id]
            initial_values.insert(point_key(point_id), point.position)
            for keyframe_id, feature_index in point.sightings.items():
                if keyframe_id not in members:  # keyframe isn't in this solve: no pose for it
                    continue
                features = slam_map.keyframes[keyframe_id].features
                u, v = features.pixels[feature_index]
                depth = features.depth[feature_index]
                pyramid_level = int(features.pyramid_level[feature_index])
                # Noise: per pyramid level (virtual model), or per sighting (explicit model,
                # depends on its depth); information is None for the virtual model.
                if self.config.depth_model == "explicit":
                    noise, information = self._explicit_noise(pyramid_level, float(depth))
                else:
                    noise, information = self._sighting_noise(pyramid_level), None
                # Measurement (u, u_R, v): u_R = u - fx * b / depth is where the virtual right
                # camera would see the point.
                factor = gtsam.GenericStereoFactor3D(
                    gtsam.StereoPoint2(u, u - self.focal_times_baseline / depth, v),
                    noise,
                    pose_key(keyframe_id),
                    point_key(point_id),
                    self.stereo_calibration,
                )
                graph.add(factor)
                sightings.append((factor, point_id, keyframe_id, pyramid_level, information))

        # Dense links between consecutive keyframes, if enabled. Only links with both ends in
        # this solve, and not both anchored (a spring between two fixed poses changes nothing).
        self._link_factors = []
        if self.config.dense_links:
            for (older_id, newer_id), (relative_pose, information) in slam_map.links.items():
                both_in_window = older_id in members and newer_id in members
                if both_in_window and not (older_id in fixed and newer_id in fixed):
                    noise = self._link_noise(relative_pose, information)
                    if noise is not None:
                        factor = gtsam.BetweenFactorPose3(
                            pose_key(older_id), pose_key(newer_id),
                            gtsam.Pose3(relative_pose), noise,
                        )  # fmt: skip
                        graph.add(factor)
                        self._link_factors.append(factor)
        return graph, initial_values, sightings
