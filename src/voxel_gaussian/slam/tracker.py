"""Keyframe tracker (SLAM step 2): ORB on every frame; dense + bundle adjustment per keyframe.

Every frame (cheap, ~5 ms):
  1. Predict the pose: the camera repeats its last motion (constant velocity).
  2. Match the frame's ORB features with the CURRENT KEYFRAME's map points (not the previous
     frame's), and solve the pose from those 2D-3D matches (RANSAC + refinement), starting
     from the prediction. Frames don't pass their errors on to each other: only keyframe to
     keyframe steps add up.
  3. Quality check: enough inliers, and close to the prediction (the camera can't jump).
  4. If that fails, in order:
       a. dense alignment (Open3D) with the keyframe, starting from the prediction;
       b. the keyframe has drifted out of view: make the last good frame a keyframe, retry;
       c. relocalize: match against every keyframe, keep the best;
       d. lost: keep the prediction, count it.
  5. New keyframe when matches drop below 75% of the keyframe's first frame, or the camera
     moved 10 cm / turned 6 degrees, or after 30 frames. Never from a lost frame.

Every keyframe (expensive, ~200 ms):
  - dense alignment with the previous keyframe (more iterations): a precise motion, which sets
    the new keyframe's pose, plus its 6x6 information matrix for bundle adjustment;
  - map points: features matched during tracking reuse their point; more are found among the
    neighbouring keyframes (descriptor match + must project within `fuse_px`); the remaining
    features with depth become new points;
  - alignment to the settled voxel map (mapper.py, tsdf_icp.py), a link in bundle adjustment;
  - local bundle adjustment (local_ba.py), unless switched off (= step 2a, keyframes only);
  - keyframes that left bundle adjustment's window are fused into the voxel map.

Poses: frame pose = its keyframe's pose @ camera_to_keyframe, so moving a keyframe moves its
frames.
"""

import time

import cv2
import numpy as np

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.common.config import SlamConfig, TSDFConfig
from voxel_gaussian.slam import association
from voxel_gaussian.slam.dense_odometry import DenseOdometry
from voxel_gaussian.slam.features import (
    OrbExtractor,
    hamming_distances,
    match,
    pose_change,
    refine_pose_with_depth,
    solve_pnp,
    stereo_residuals,
)
from voxel_gaussian.slam.keyframe import Map
from voxel_gaussian.slam.mapper import Mapper
from voxel_gaussian.slam.schema import (
    Candidate,
    Features,
    FrameRecord,
    Keyframe,
    TrackingStatus,
)
from voxel_gaussian.slam.timing import StageTimer

# bits set in each byte value 0..255: counts differing descriptor bits after an XOR
POPCOUNT = np.array([bin(value).count("1") for value in range(256)], np.uint8)
# share, combined matcher: bands of pixel distance from the expected spot (name, upper limit)
PIXEL_BANDS = [("0_3", 3.0), ("3_6", 6.0), ("6_10", 10.0), ("10_20", np.inf)]


def _device_sync(device):
    """Function that waits for queued GPU work on `device` (None on the CPU)."""
    import torch

    device_type = torch.device(device).type
    if device_type == "cuda":
        return torch.cuda.synchronize
    if device_type == "mps":
        return torch.mps.synchronize
    return None


class Tracker:
    """Keyframe tracker: ORB + PnP per frame, dense links and bundle adjustment per keyframe."""

    def __init__(
        self,
        intrinsics: Intrinsics,
        config: SlamConfig,
        tsdf: TSDFConfig | None = None,
        device="cpu",
    ):
        self.intrinsics, self.config, self.tracker_config = intrinsics, config, config.tracker
        # Time per stage (results.yaml "timing"); waits for the voxel map's GPU, if any.
        self.timer = StageTimer(_device_sync(device) if config.map.enabled else None)
        # Shuffles matches before RANSAC when slam.seed is set (see features.solve_pnp).
        self.rng = None if config.seed is None else np.random.default_rng(config.seed)

        # --- The building blocks
        self.extract_features = OrbExtractor(
            config.orb, config.depth_max, config.tracker.edge_depth_ratio
        )
        self.dense_odometry = DenseOdometry(intrinsics, config.dense, config.depth_max)
        self.map = Map()  # keyframes, map points, dense links between keyframes
        # Optional parts, each switched on in the YAML: bundle adjustment corrects keyframe
        # poses and points; the mapper builds the voxel map and aligns new keyframes to it.
        self.bundle_adjustment = None
        if config.ba.solver not in ("window", "incremental"):
            raise ValueError("slam.ba.solver must be window or incremental")
        if config.ba.enabled and config.ba.solver == "incremental":
            from voxel_gaussian.slam.global_ba import GlobalBA  # needs gtsam

            # M7: one growing graph of the whole map instead of a window
            self.bundle_adjustment = GlobalBA(
                intrinsics, config.ba, config.orb.scale_factor, self.timer
            )
        elif config.ba.enabled:
            from voxel_gaussian.slam.local_ba import LocalBA  # needs gtsam

            self.bundle_adjustment = LocalBA(
                intrinsics, config.ba, config.orb.scale_factor, self.timer
            )
        self.mapper = (
            Mapper(intrinsics, tsdf, config.map, device, self.timer)
            if config.map.enabled and tsdf
            else None
        )
        # Revisit search through the voxel map (slam/revisit.py). It replaces the pose-based
        # map reuse (_revisit below): both merge points and move poses for the same drift, so
        # only one may run, and the comparison between them stays clean.
        # Sharing points by position (_share_by_position) replaces both the old reuse and the
        # descriptor-first sharing with neighbours (_fuse_points): one way to find points.
        # Noise model for every pixel + depth measurement outside bundle adjustment (tracking
        # refinement, the share guards, tracking by projection), the same as bundle
        # adjustment's (ba.depth_model): passed as keyword arguments to features.py's functions.
        if config.ba.depth_model not in ("virtual", "explicit"):
            raise ValueError("slam.ba.depth_model must be virtual or explicit")
        self.noise_model = {
            "depth_noise": (config.ba.depth_sigma, config.ba.depth_sigma_quad)
            if config.ba.depth_model == "explicit"
            else None,
            "pixel_scale": config.ba.pixel_sigma_scale,
        }
        if config.tracker.keyframe_rule not in ("inliers", "well_seen"):
            raise ValueError("slam.tracker.keyframe_rule must be inliers or well_seen")
        if config.share.matcher not in ("descriptor", "combined", "icp"):
            raise ValueError("slam.share.matcher must be descriptor, combined or icp")
        if config.share.enabled:
            if config.reuse.enabled or config.revisit.enabled:
                raise ValueError("slam.share replaces slam.reuse and slam.revisit: switch them off")
            if not config.ba.enabled:
                raise ValueError("slam.share needs slam.ba switched on")
        # what _share_by_position attached and why it skipped points (results.yaml "share")
        self.share_stats = dict.fromkeys(
            [
                "in_view", "angle", "no_depth", "depth_disagree", "no_feature_near",
                "attached_recent", "attached_old", "old_detached_error", "old_detached_too_few",
                # combined matcher only
                "no_feature_in_window", "pairs_in_window", "pairs_look_alike", "not_mutual",
                "ties_duplicate", "ties_drift_copy", "ties_skipped",
                "attached_0_3px", "attached_3_6px", "attached_6_10px", "attached_10_20px",
            ],
            0,
        )  # fmt: skip
        # combined matcher: pairs of points that tied for one feature, (low id, high id) ->
        # "duplicate" or "drift_copy"; candidates for merging in milestone M5
        self.duplicate_candidates: dict[tuple[int, int], str] = {}
        # share.truth_check: every new sighting with what run_slam needs to judge it against
        # the true poses (see _record_tie)
        self.tie_records: list[dict] = []
        # icp share matcher: per keyframe, the drift correction used for old points
        self.share_drift: list[dict] = []
        for key in ("drift_from_voxel", "drift_from_features", "drift_from_none", "icp_rounds"):
            self.share_stats[key] = 0
        # points.merge / points.cull: what _maintain_points did (results.yaml "points")
        self.points_stats = dict.fromkeys(
            ["merged", "merge_rejected_shared", "merge_rejected_look", "culled_lonely",
             "culled_rarely_found"],
            0,
        )  # fmt: skip
        # tracker.track_by_projection: how per-frame tracking by position went
        self.projection_stats = dict.fromkeys(
            ["tried", "ok", "few_points", "few_matches", "few_inliers", "jump"], 0
        )
        self.revisit = None
        if config.revisit.enabled:
            if config.reuse.enabled:
                raise ValueError("slam.revisit and slam.reuse can't both be on: pick one")
            if self.bundle_adjustment is None or self.mapper is None:
                raise ValueError("slam.revisit needs slam.ba and slam.map switched on")
            from voxel_gaussian.slam.revisit import Revisit

            self.revisit = Revisit(
                intrinsics, config.revisit, config.orb, config.map.settle_after,
                config.ba.min_shared_points, self.rng,
            )  # fmt: skip

        # --- Tracking state, updated by every frame
        self.frames: list[FrameRecord] = []  # result of every frame so far, in order
        self.current_keyframe: Keyframe | None = None  # reference for tracking new frames
        self.last_tracked: Candidate | None = None  # last well-tracked frame
        # camera motion over the last frame (4x4 transform), assumed to repeat for the next
        self.previous_to_current_motion = np.eye(4)
        self.last_good_pose: np.ndarray | None = None  # pose of the last tracked frame
        self.lost_streak = 0  # consecutive lost frames

        # --- Statistics for the run report (results.yaml)
        self.bundle_adjustment_stats: list[dict] = []  # one entry per optimization
        self.keyframe_ms: list[float] = []  # time spent making each keyframe
        self.dense_links = [0, 0]  # keyframe-to-keyframe dense links: succeeded, failed
        self.reuse = {"tried": 0, "accepted": 0, "merged": 0, "correction_cm": []}
        self.finish_ms = 0.0  # final fusion after the last frame (outside process())
        # step lengths the depth refinement rejected because they raised its error
        self.refine_rejected_steps = 0

    # ------------------------------------------------------------------ results

    def poses(self) -> np.ndarray:
        """(N, 4, 4) camera -> world pose of every frame, with the latest keyframe poses."""
        # Computed now, not stored: bundle adjustment may have moved the keyframes since the
        # frames were tracked, and each frame follows its keyframe.
        if not self.tracker_config.interpolate_frames:
            return np.stack([self._pose(frame_index) for frame_index in range(len(self.frames))])
        return np.stack(
            [self._blended_pose(frame_index) for frame_index in range(len(self.frames))]
        )

    def _blended_pose(self, frame_index: int) -> np.ndarray:
        """tracker.interpolate_frames: a frame between keyframes k and k+1 follows both.

        Rigidly attached to k, its pose is pose_a = T_k @ (frame relative to k); attached to
        k+1, pose_b = T_k+1 @ (frame relative to k+1), that relation stored when k+1 was made.
        When bundle adjustment later moves k and k+1 differently, pose_a and pose_b differ: the
        frame takes a blend, weighted by where it sits in time between the two keyframes
        (t = 0 at k, 1 at k+1). Translation: straight-line blend. Rotation: turn from pose_a's
        rotation towards pose_b's by the share t of the rotation between them."""
        record = self.frames[frame_index]
        pose_a = self._pose(frame_index)
        if record.next_keyframe_id < 0:  # after the last keyframe: only one neighbour
            return pose_a
        keyframe = self.map.keyframes[record.keyframe_id]
        next_keyframe = self.map.keyframes[record.next_keyframe_id]
        pose_b = next_keyframe.camera_to_world @ record.camera_to_next
        t = (frame_index - keyframe.frame) / max(1, next_keyframe.frame - keyframe.frame)
        rotation_between = cv2.Rodrigues(pose_a[:3, :3].T @ pose_b[:3, :3])[0]
        blended = np.eye(4)
        blended[:3, :3] = pose_a[:3, :3] @ cv2.Rodrigues(t * rotation_between)[0]
        blended[:3, 3] = (1 - t) * pose_a[:3, 3] + t * pose_b[:3, 3]
        return blended

    def keyframe_poses(self) -> tuple[list[int], np.ndarray]:
        """(frame index of each keyframe, (num_keyframes, 4, 4) camera -> world poses)."""
        keyframes = self.map.keyframes
        frame_indices = [keyframe.frame for keyframe in keyframes]
        camera_to_world_poses = np.stack([keyframe.camera_to_world for keyframe in keyframes])
        return frame_indices, camera_to_world_poses

    # ------------------------------------------------------------------ per frame

    def process(self, color: np.ndarray, depth: np.ndarray) -> tuple[TrackingStatus, bool]:
        """Track one RGB-D frame and make it a keyframe if needed.

        Returns (how its pose was found, whether it became a keyframe).

        Tries the cheapest way to find the pose first and falls back only when it fails:
        features vs. the current keyframe -> dense alignment -> promote the last good frame
        to keyframe and retry features -> relocalize against every keyframe -> lost.
        """
        frame_index = len(self.frames)  # this frame's position in the run
        with self.timer("frame.extract"):
            features = self.extract_features(color, depth)

        # --- First frame: it defines the world origin and becomes keyframe 0.
        if self.current_keyframe is None:
            self._new_keyframe(Candidate(frame_index, np.eye(4), features, color, depth, []))
            self._record(np.eye(4), TrackingStatus.INIT)
            return TrackingStatus.INIT, True

        # --- Predict: assume the camera repeats its last frame-to-frame motion.
        # The prediction seeds the pose solvers and rejects implausible jumps.
        previous_pose = self._pose(frame_index - 1)
        predicted_pose = previous_pose @ self.previous_to_current_motion

        # --- Attempt 1: match ORB features with the current keyframe's map points (PnP),
        # or (tracker.track_by_projection) with the local map by position, PnP as its backup.
        camera_to_world = None
        if self.tracker_config.track_by_projection:
            with self.timer("frame.projection"):
                camera_to_world, matched_points, inliers = self._track_projection(
                    features, depth, predicted_pose
                )
        if camera_to_world is None:
            camera_to_world, matched_points, inliers = self._track_pnp(
                self.current_keyframe, features, predicted_pose
            )
        status = TrackingStatus.PNP

        # --- Attempt 2: dense alignment of the whole image with the current keyframe.
        # It gives a pose but no feature matches: matched_points and inliers keep the
        # empty values of the failed attempt 1.
        if camera_to_world is None:
            with self.timer("frame.dense"):
                camera_to_world = self._track_dense(color, depth, predicted_pose)
            status = TrackingStatus.DENSE

        # --- Attempt 3: the current keyframe has probably drifted out of view.
        # Make the last well-tracked frame a keyframe (it sees what this frame sees) and
        # match features against it. Skipped if that frame already is the keyframe.
        last = self.last_tracked
        if (
            camera_to_world is None
            and last is not None
            and last.index != self.current_keyframe.frame
        ):
            pose_when_tracked = last.camera_to_world
            self._promote(last)
            # Turning it into a keyframe can move its pose (dense link, bundle adjustment);
            # move the prediction by the same correction so it stays consistent.
            predicted_pose = (
                self.current_keyframe.camera_to_world
                @ np.linalg.inv(pose_when_tracked)
                @ predicted_pose
            )
            # the previous frame's pose may have moved with it too
            previous_pose = self._pose(frame_index - 1)
            # timed: the retry only (the keyframe built by _promote is timed as "keyframe")
            with self.timer("frame.promoted"):
                camera_to_world, matched_points, inliers = self._track_pnp(
                    self.current_keyframe, features, predicted_pose, "frame.promoted"
                )
            status = TrackingStatus.PROMOTED

        # --- Attempt 4: relocalize. Try every keyframe without a prediction; if one
        # works, it becomes the current keyframe.
        if camera_to_world is None and self.tracker_config.relocalize:
            with self.timer("frame.relocalize"):
                camera_to_world, matched_points, inliers = self._relocalize(features)
            status = TrackingStatus.RELOCALIZED

        # --- Everything failed: keep the predicted pose so the trajectory has no gap,
        # and count how long we have been lost (relocalization searches wider after a while).
        if camera_to_world is None:
            self._record(predicted_pose, TrackingStatus.LOST)
            self.lost_streak += 1
            # Stop repeating the last motion: each lost frame is recorded at its prediction,
            # so the guess would otherwise keep sliding along a straight line for as long as
            # tracking stays lost. Hold still at this frame's pose instead.
            # Note for milestone 6.5 (relocalization removed): recovery after a long lost
            # stretch then depends on the max_jump check around this held pose; re-check it.
            self.previous_to_current_motion = np.eye(4)
            return TrackingStatus.LOST, False

        # --- Success: update the state used to track the next frame.
        self.lost_streak, self.last_good_pose = 0, camera_to_world

        # Motion to repeat for the next prediction. After relocalizing, the jump back onto
        # the map is a correction, not a real camera motion, so assume standing still.
        if status == TrackingStatus.RELOCALIZED:
            self.previous_to_current_motion = np.eye(4)
        else:
            self.previous_to_current_motion = np.linalg.inv(previous_pose) @ camera_to_world

        # The first feature-matched frame of a keyframe sets its reference inlier count;
        # a new keyframe is made once later frames match clearly fewer points.
        matched_features = status in (TrackingStatus.PNP, TrackingStatus.PROMOTED)
        # keyframe_rule well_seen: the same count over points seen by >= 2 keyframes only
        # (points seen once may be noise or about to be culled; stable points measure overlap)
        well_seen = sum(
            1
            for _, point_id in matched_points
            if point_id in self.map.points and len(self.map.points[point_id].sightings) >= 2
        )
        if matched_features and self.current_keyframe.reference_inliers == 0:
            self.current_keyframe.reference_inliers = inliers
            self.current_keyframe.reference_well_seen = well_seen

        # Keep the frame (with its feature-to-map-point matches) in case it becomes a
        # keyframe now, or is promoted later by attempt 3. Dense tracking has no matches.
        candidate = Candidate(
            frame_index, camera_to_world, features, color, depth,
            matched_points if status != TrackingStatus.DENSE else [],
        )  # fmt: skip
        self._record(camera_to_world, status)

        # --- New keyframe? (weak tracking, too few matches, moved or turned too far,
        # or too many frames since the last one; see _needs_keyframe)
        if self._needs_keyframe(candidate, status, inliers, well_seen):
            self._promote(candidate)
            # Making the keyframe may move its pose (dense link, map reuse, bundle
            # adjustment): predict the next frame from where it ended up, not from where
            # it was tracked.
            keyframe_pose = self.current_keyframe.camera_to_world
            self.previous_to_current_motion = (
                np.linalg.inv(self._pose(frame_index - 1)) @ keyframe_pose
            )
            self.last_good_pose = keyframe_pose
            return status, True

        # Not a keyframe: remember it as the fallback for attempt 3 on later frames.
        self.last_tracked = candidate
        return status, False

    def _promote(self, candidate: Candidate) -> None:
        """Make an already recorded frame a keyframe; its record then points to it."""
        status = self.frames[candidate.index].status  # keep how the frame was tracked
        self._new_keyframe(candidate)
        # The frame now IS its keyframe: identity pose relative to it, so it moves with it.
        self.frames[candidate.index] = FrameRecord(self.current_keyframe.id, np.eye(4), status)

    def _pose(self, frame_index: int) -> np.ndarray:
        """Current camera -> world pose of a frame (through its keyframe)."""
        record = self.frames[frame_index]
        keyframe = self.map.keyframes[record.keyframe_id]
        return keyframe.camera_to_world @ record.camera_to_keyframe

    def _record(self, camera_to_world: np.ndarray, status: TrackingStatus) -> None:
        """Store the next frame's pose relative to the current keyframe."""
        # Stored relative to the keyframe (not in world coordinates), so that when bundle
        # adjustment later moves the keyframe, the frame moves with it.
        keyframe = self.current_keyframe
        camera_to_keyframe = np.linalg.inv(keyframe.camera_to_world) @ camera_to_world
        self.frames.append(FrameRecord(keyframe.id, camera_to_keyframe, status))

    def _plausible(self, camera_to_world: np.ndarray, predicted_pose: np.ndarray) -> bool:
        """True if the pose is within the allowed jump of the predicted pose."""
        # A real camera can't teleport between two frames: a pose far from the prediction
        # means the solver latched onto wrong matches.
        distance, angle = pose_change(predicted_pose, camera_to_world)
        return (
            distance < self.tracker_config.max_jump_translation
            and angle < self.tracker_config.max_jump_rotation_deg
        )

    def _track_pnp(
        self,
        keyframe: Keyframe,
        features: Features,
        predicted_pose: np.ndarray | None,
        timing: str = "frame",
    ):
        """Pose from matches with keyframe's map points.

        Returns (camera_to_world, matched_points, inlier count) or (None, [], 0).
        Without a prediction (relocalization) there is no starting guess and no jump check.
        timing: prefix of this call's stage names, so fallbacks are not counted as attempt 1."""
        orb_config = self.config.orb
        # 1. Match this frame's descriptors with the keyframe features that have a map point
        # (only those have a known 3D position).
        with self.timer(f"{timing}.match"):
            has_point = np.flatnonzero(keyframe.point_ids >= 0)
            frame_indices, keyframe_indices = match(
                features.descriptors, keyframe.features.descriptors[has_point], orb_config.ratio
            )
            point_ids = keyframe.point_ids[has_point[keyframe_indices]]
            world_points = np.array(
                [self.map.points[point_id].position for point_id in point_ids]
            ).reshape(-1, 3)

        # 2. Pose from the 2D-3D matches (RANSAC ignores wrong matches), starting from the
        # prediction. The solver works with world -> camera, the inverse of our poses.
        with self.timer(f"{timing}.pose_solve"):
            guess = None if predicted_pose is None else np.linalg.inv(predicted_pose)
            world_to_camera, inlier_indices = solve_pnp(
                world_points, features.pixels[frame_indices], self.intrinsics,
                orb_config.ransac_px, orb_config.min_inliers, guess, self.rng,
            )  # fmt: skip
        if world_to_camera is None:
            return None, [], 0

        # 3. Optional refinement that also uses each feature's measured depth, not only its
        # pixel position (the same measurement bundle adjustment uses).
        if self.tracker_config.refine_with_depth:
            with self.timer(f"{timing}.depth_refine"):
                world_to_camera, rejected_steps = refine_pose_with_depth(
                    world_to_camera, world_points[inlier_indices],
                    features.subset(frame_indices[inlier_indices]), self.intrinsics,
                    self.config.ba.baseline, orb_config.scale_factor, self.config.ba.chi2,
                    **self.noise_model,
                )  # fmt: skip
                self.refine_rejected_steps += rejected_steps
        camera_to_world = np.linalg.inv(world_to_camera)

        # 4. Reject a pose that jumped too far from the prediction.
        if predicted_pose is not None and not self._plausible(camera_to_world, predicted_pose):
            return None, [], 0

        # The inlier matches, as (feature index in this frame, map point id): a new keyframe
        # made from this frame reuses those map points instead of creating duplicates.
        matched_points = list(
            zip(
                frame_indices[inlier_indices].tolist(),
                point_ids[inlier_indices].tolist(),
                strict=True,
            )
        )
        return camera_to_world, matched_points, len(inlier_indices)

    def _track_dense(self, color, depth, predicted_pose) -> np.ndarray | None:
        """Pose by dense alignment with the current keyframe, or None if it fails."""
        keyframe = self.current_keyframe
        # Dense alignment works relative to the keyframe: start from the predicted pose
        # expressed in the keyframe's frame, then convert the result back to world.
        success, camera_to_keyframe, _ = self.dense_odometry.align(
            self.dense_odometry.rgbd(color, depth),
            self._rgbd(keyframe),
            np.linalg.inv(keyframe.camera_to_world) @ predicted_pose,
        )
        camera_to_world = keyframe.camera_to_world @ camera_to_keyframe
        # Even a "successful" alignment is rejected if it jumped too far.
        if success and self._plausible(camera_to_world, predicted_pose):
            return camera_to_world
        return None

    def _rgbd(self, keyframe: Keyframe):
        """The keyframe's Open3D RGB-D image, rebuilt from its colour and depth if it was
        dropped (tracker.keep_old_rgbd false) and the keyframe is needed again (relocalized)."""
        if keyframe.rgbd is None:
            keyframe.rgbd = self.dense_odometry.rgbd(keyframe.color, keyframe.depth)
        return keyframe.rgbd

    def _relocalize(self, features: Features):
        """Lost: try every keyframe with no prediction; keep the one with the most inliers.

        A look-alike place elsewhere in the room can also give many inliers, so the pose must
        be near the last good one, unless the camera has been lost for a while."""
        # Lost for long (or never tracked): the camera may really be anywhere by now.
        search_anywhere = (
            self.last_good_pose is None or self.lost_streak >= self.tracker_config.reloc_free_after
        )
        best_pose, best_matches, best_inliers, best_keyframe = None, [], 0, None
        for keyframe in self.map.keyframes:
            camera_to_world, matched_points, inliers = self._track_pnp(
                keyframe, features, None, "frame.relocalize"
            )
            # No prediction to check against, so demand twice the usual inliers, and only
            # keep a keyframe that beats the best one so far.
            if (
                camera_to_world is None
                or inliers < 2 * self.config.orb.min_inliers
                or inliers <= best_inliers
            ):
                continue
            # Must also be near the last good pose, unless searching anywhere.
            if (
                search_anywhere
                or pose_change(self.last_good_pose, camera_to_world)[0]
                < self.tracker_config.reloc_max_distance
            ):
                best_pose, best_matches, best_inliers = camera_to_world, matched_points, inliers
                best_keyframe = keyframe
        # Track the next frames against the keyframe that recognized this place.
        if best_keyframe is not None:
            self.current_keyframe = best_keyframe
        return best_pose, best_matches, best_inliers

    def _needs_keyframe(
        self, candidate: Candidate, status: TrackingStatus, inliers: int, well_seen: int = 0
    ) -> bool:
        """True if the tracked frame should become the next keyframe."""
        keyframe, rules = self.current_keyframe, self.tracker_config
        distance, angle = pose_change(keyframe.camera_to_world, candidate.camera_to_world)
        # tracker.dense_forces_keyframe false: a dense-tracked frame becomes a keyframe only
        # through the other rules (dense tracking often recovers on its own next frame)
        forcing = (
            (TrackingStatus.DENSE, TrackingStatus.RELOCALIZED)
            if rules.dense_forces_keyframe
            else (TrackingStatus.RELOCALIZED,)
        )
        if rules.keyframe_rule == "well_seen":
            matches, reference = well_seen, keyframe.reference_well_seen
        else:
            matches, reference = inliers, keyframe.reference_inliers
        return (
            # features failed (dense) or the camera just came back (reloc): get a fresh
            # reference so the next frames can match features again
            status in forcing
            # clearly fewer matches than the keyframe's first frame had: view is drifting away
            or matches < rules.keyframe_min_inlier_ratio * reference
            # moved or turned too far from the keyframe
            or distance > rules.keyframe_max_translation
            or angle > rules.keyframe_max_rotation_deg
            # too many frames since the keyframe, even if nothing else triggered
            or candidate.index - keyframe.frame >= rules.keyframe_max_frames
        )

    # ------------------------------------------------------------------ per keyframe

    def _new_keyframe(self, candidate: Candidate) -> None:
        """Turn a tracked frame into a keyframe (timed as the "keyframe" stage)."""
        with self.timer("keyframe"):
            self._build_keyframe(candidate)

    def _build_keyframe(self, candidate: Candidate) -> None:
        """Turn a tracked frame into a keyframe: dense link, map points, BA, fusion."""
        start_time = time.perf_counter()
        timer = self.timer

        # --- Build the keyframe. Only features with usable depth are kept (a map point
        # needs a 3D position), so feature indices shift: remember old -> new (-1 = dropped).
        with timer("keyframe.build"):
            has_depth = candidate.features.depth > 0
            index_in_keyframe = -np.ones(len(has_depth), int)  # frame feature -> keyframe feature
            index_in_keyframe[has_depth] = np.arange(has_depth.sum())
            keyframe = Keyframe(
                id=len(self.map.keyframes),
                frame=candidate.index,
                camera_to_world=candidate.camera_to_world.copy(),
                features=candidate.features.subset(has_depth),
                point_ids=-np.ones(int(has_depth.sum()), int),
                rgbd=self.dense_odometry.rgbd(candidate.color, candidate.depth),
                color=candidate.color,
                depth=candidate.depth,
            )
        # --- Dense link to the previous keyframe: a precise motion (more iterations than
        # tracking) that also sets the new keyframe's pose. Bundle adjustment uses it as a
        # spring between the two keyframes. Rejected if it jumped too far from the tracked pose.
        previous = self.current_keyframe
        # tracker.keyframe_dense_link false: only when the frame was dense-tracked (no feature
        # matches), where it is the only precise motion; feature-tracked keyframes keep their
        # tracked pose and bundle adjustment gets no link for them.
        wants_link = self.tracker_config.keyframe_dense_link or not candidate.matched_points
        if previous is not None and wants_link:
            with timer("keyframe.dense_link"):
                success, relative_pose, information = self.dense_odometry.align(
                    keyframe.rgbd, self._rgbd(previous),
                    np.linalg.inv(previous.camera_to_world) @ candidate.camera_to_world,
                    self.tracker_config.keyframe_dense_iterations,
                )  # fmt: skip
                linked_pose = previous.camera_to_world @ relative_pose
                if success and self._plausible(linked_pose, candidate.camera_to_world):
                    keyframe.camera_to_world = linked_pose
                    self.map.links[(previous.id, keyframe.id)] = (relative_pose, information)
                    self.dense_links[0] += 1
                else:
                    self.dense_links[1] += 1
        self.map.keyframes.append(keyframe)

        # --- Give each feature a map point: reuse existing points wherever possible (shared
        # points are what lets bundle adjustment tie keyframes together), new ones otherwise.
        # Without bundle adjustment nothing reconciles old points with new keyframe poses, so
        # sharing points would mix two slightly different versions of the world: each keyframe
        # then keeps only its own points (steps 1-3 need bundle adjustment).
        # The icp share matcher takes its drift estimate for old points from the voxel-map
        # alignment, so that runs first here. It only needs the keyframe's pose, which sharing
        # doesn't change, and the same result is the bundle adjustment link in step 5.
        aligns_to_map = (
            self.mapper is not None
            and self.bundle_adjustment is not None
            and self.config.map.icp_links
        )
        align_first = (
            aligns_to_map and self.config.share.enabled and self.config.share.matcher == "icp"
        )
        early_map_link = None
        if align_first:
            with timer("keyframe.voxel_alignment"):
                early_map_link = self.mapper.align(keyframe)
        revisited = []
        if self.bundle_adjustment is not None:
            with timer("keyframe.point_sharing"):
                # 1. sightings found while tracking: same points again (skip features dropped
                # for lacking depth, and points deleted since as outliers)
                for frame_feature, point_id in candidate.matched_points:
                    point = self.map.points.get(point_id)
                    keyframe_feature = index_in_keyframe[frame_feature]
                    if (
                        keyframe_feature >= 0
                        and point is not None
                        and keyframe.id not in point.sightings
                    ):
                        if self.config.share.truth_check:  # baseline for the share ties
                            self._record_tie(
                                keyframe, int(keyframe_feature), point_id, "tracking",
                                float("nan"), "n/a",
                            )  # fmt: skip
                        self.map.observe(point_id, keyframe, int(keyframe_feature))
                # 2. more shared points: by position (slam.share), or else from the neighbouring
                # keyframes: the previous one, then those sharing most points with it, up to the
                # bundle adjustment window
                if self.config.share.enabled:
                    self._share_by_position(keyframe, early_map_link)
                elif previous is not None:
                    neighbours = [previous.id] + [
                        neighbour_id
                        for neighbour_id, _ in self.map.covisible(previous)
                        if neighbour_id != keyframe.id
                    ]
                    for neighbour_id in neighbours[: self.config.ba.window]:
                        self._fuse_points(keyframe, self.map.keyframes[neighbour_id])
            # 3. coming back to an area mapped long ago: reuse (and merge into) its points
            if self.config.reuse.enabled:
                with timer("keyframe.map_reuse"):
                    revisited = self._revisit(keyframe)
        # 4. every remaining feature with depth becomes a new point: lift the pixel to 3D
        # with its depth (camera frame), then move it into the world with the keyframe pose
        with timer("keyframe.new_points"):
            rotation = keyframe.camera_to_world[:3, :3]
            translation = keyframe.camera_to_world[:3, 3]
            for feature_index in np.flatnonzero(keyframe.point_ids < 0):
                (u, v) = keyframe.features.pixels[feature_index]
                depth_value = keyframe.features.depth[feature_index]
                camera_point = self.intrinsics.backproject(
                    np.array([u]), np.array([v]), np.array([depth_value])
                )[0]
                self.map.add_point(
                    rotation @ camera_point + translation, keyframe, int(feature_index)
                )

        # 4b. revisit search (slam.revisit): ties this keyframe to old ones seeing the same
        # blocks, moves the not-yet-fused keyframes onto the old map; those old keyframes are
        # then held fixed in bundle adjustment. After step 4, so its own points can be merged.
        hold_fixed, moved_by_revisit = [], []
        if self.revisit is not None:
            with timer("keyframe.revisit"):
                hold_fixed, moved_by_revisit = self.revisit(self.map, self.mapper, keyframe)

        # 5. align to the settled voxel map: a pull towards where the surface says keyframe is
        # (only useful with bundle adjustment, which is what applies that pull)
        map_links = {}
        if (
            self.mapper is not None
            and self.bundle_adjustment is not None
            and self.config.map.icp_links
        ):
            if align_first:  # already done before sharing
                map_link = early_map_link
            else:
                with timer("keyframe.voxel_alignment"):
                    map_link = self.mapper.align(keyframe)
            if map_link is not None:
                map_links[keyframe.id] = map_link

        # The new keyframe is the reference for the next frames. Clear last_tracked: that
        # frame is older than the keyframe now, so it is no use as a fallback.
        self.current_keyframe, self.last_tracked = keyframe, None
        # Local bundle adjustment: correct this keyframe, its neighbours and their points
        # together (needs at least two keyframes).
        # moved_by_ba: keyframes bundle adjustment gave new poses (none without it, or if it
        # had nothing to optimize), the only ones that can have moved since they were fused.
        moved_by_ba = []
        if self.bundle_adjustment is not None and len(self.map.keyframes) > 1:
            with timer("keyframe.ba"):
                ba_stats = self.bundle_adjustment.optimize(
                    self.map, keyframe, revisited, map_links, hold_fixed
                )
            self.bundle_adjustment_stats.append(ba_stats)
            moved_by_ba = ba_stats.get("moved", [])
        # The revisit moves only keyframes not yet fused, so the mapper should find none of
        # them in the map; passing them anyway keeps "check only what moved" safe if it ever
        # does move a fused one.
        moved_by_ba = sorted(set(moved_by_ba) | set(moved_by_revisit))
        # 6. fuse keyframes that have settled; re-fuse fused ones that bundle adjustment moved
        if self.mapper is not None:
            with timer("keyframe.mapper"):
                self.mapper.update(self.map, keyframe.id, moved_by_ba)
        # 7. keep the map clean (points.merge / points.cull). After bundle adjustment, so the
        # positions compared are the refined ones.
        if self.config.points.merge or self.config.points.cull:
            with timer("keyframe.points"):
                self._maintain_points(keyframe)
        if previous is not None:
            # tracker.interpolate_frames: the frames between the previous keyframe and this one
            # also remember where they are relative to this one (poses as they stand now)
            if self.tracker_config.interpolate_frames:
                world_to_new = np.linalg.inv(keyframe.camera_to_world)
                for frame_index in range(previous.frame + 1, candidate.index):
                    record = self.frames[frame_index]
                    if record.keyframe_id == previous.id:
                        record.next_keyframe_id = keyframe.id
                        record.camera_to_next = world_to_new @ self._pose(frame_index)
            # tracker.keep_old_rgbd false: only the current keyframe needs its Open3D image
            if not self.tracker_config.keep_old_rgbd:
                previous.rgbd = None
        self.keyframe_ms.append((time.perf_counter() - start_time) * 1000)

    def finish(self) -> None:
        """End of the run: fuse the keyframes that were still being optimized.

        Not part of the per-stage timing (it runs after the last frame): timed as finish_ms."""
        if self.mapper is not None:
            start_time = time.perf_counter()
            with self.timer.paused():
                self.mapper.finish(self.map)
                if self.timer.sync is not None:
                    self.timer.sync()
            self.finish_ms = (time.perf_counter() - start_time) * 1000

    def _share_by_position(self, keyframe: Keyframe, voxel_link: dict | None = None) -> None:
        """Attach keyframe's free features to the map points already in view (recent or old).

        We know roughly where the camera is, so we know where each existing point must appear
        in the image; looks only decide among the features close to that spot:
          1. every point this keyframe doesn't see yet, projected with its pose: in front of
             the camera and inside the image;
          2. seen from a similar angle: some camera that saw the point looked at it within
             max_angle_deg of our direction (ORB descriptors change with the viewpoint);
          3. not hidden and really there: our measured depth at that pixel agrees with the
             point's depth within depth_agree (much less = something in front of it);
          4. a free feature within search_px whose descriptor is within max_hamming of the
             point's, taken from its camera with the closest angle; best pairs first, each
             feature and point used once;
          5. old points (seen only by keyframes at least old_after keyframes back) are where a
             wrong tie would hurt most: the pose is re-solved from them alone, those that
             disagree with it are dropped, and if fewer than min_old_points agree, none are
             kept. Recent points are left to bundle adjustment's outlier check.
        """
        config, stats, intrinsics = self.config.share, self.share_stats, self.intrinsics
        if config.matcher == "icp":  # its own flow: correction for drift, then rounds
            self._share_icp(keyframe, voxel_link)
            return
        free_features = np.flatnonzero(keyframe.point_ids < 0)
        point_ids = np.array(
            [point_id for point_id, point in self.map.points.items()
             if keyframe.id not in point.sightings],
            int,
        )  # fmt: skip
        if len(free_features) == 0 or len(point_ids) == 0:
            return
        # --- 1. In view.
        positions = np.array([self.map.points[point_id].position for point_id in point_ids])
        world_to_camera = np.linalg.inv(keyframe.camera_to_world)
        camera_points = positions @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        point_depth = camera_points[:, 2]
        safe_depth = np.maximum(point_depth, 1e-6)
        u = intrinsics.fx * camera_points[:, 0] / safe_depth + intrinsics.cx
        v = intrinsics.fy * camera_points[:, 1] / safe_depth + intrinsics.cy
        in_view = (
            (point_depth > 0.1)
            & (u >= 0) & (u < intrinsics.width - 0.5)
            & (v >= 0) & (v < intrinsics.height - 0.5)
        )  # fmt: skip
        point_ids, point_depth = point_ids[in_view], point_depth[in_view]
        projected, positions = np.stack([u, v], 1)[in_view], positions[in_view]
        stats["in_view"] += len(point_ids)
        if len(point_ids) == 0:
            return
        # --- 3. (first: cheapest) measured depth at the projected pixel agrees.
        rows = np.round(projected[:, 1]).astype(int)
        columns = np.round(projected[:, 0]).astype(int)
        measured_depth = keyframe.depth[rows, columns]
        has_depth = measured_depth > 0
        depth_gap = np.abs(measured_depth - point_depth)
        agrees = has_depth & (depth_gap <= config.depth_agree * point_depth)
        stats["no_depth"] += int((~has_depth).sum())
        stats["depth_disagree"] += int((has_depth & ~agrees).sum())
        point_ids, projected, positions = point_ids[agrees], projected[agrees], positions[agrees]
        # --- 2 + 4. Visible from a similar angle, then the matching itself.
        projected_by_point = dict(zip(point_ids.tolist(), projected, strict=True))
        if config.matcher == "combined":
            pairs, tie_kinds = self._pairs_combined(
                keyframe, point_ids, projected, positions, free_features
            )
        else:
            pairs, tie_kinds = (
                self._pairs_descriptor(keyframe, point_ids, projected, positions, free_features),
                {},
            )
        if not pairs:
            return
        # --- 5. Check the old points against one pose of their own.
        oldest_recent = keyframe.id - config.old_after
        is_old = [max(self.map.points[point_id].sightings) < oldest_recent for _, point_id in pairs]
        old_pairs = [pair for pair, old in zip(pairs, is_old, strict=True) if old]
        recent_pairs = [pair for pair, old in zip(pairs, is_old, strict=True) if not old]
        kept_old = []
        if len(old_pairs) >= config.min_old_points:
            feature_indices = np.array([feature_index for feature_index, _ in old_pairs])
            world_points = np.array(
                [self.map.points[point_id].position for _, point_id in old_pairs]
            )
            old_features = keyframe.features.subset(feature_indices)
            ba_config, scale = self.config.ba, self.config.orb.scale_factor
            pose_from_old, _ = refine_pose_with_depth(
                world_to_camera, world_points, old_features, intrinsics,
                ba_config.baseline, scale, ba_config.chi2, **self.noise_model,
            )  # fmt: skip
            _, _, squared_error, behind = stereo_residuals(
                pose_from_old, world_points, old_features, intrinsics, ba_config.baseline, scale,
                **self.noise_model,
            )  # fmt: skip
            agree_with_pose = ~behind & (squared_error <= ba_config.chi2)
            kept_old = [pair for pair, ok in zip(old_pairs, agree_with_pose, strict=True) if ok]
            stats["old_detached_error"] += len(old_pairs) - len(kept_old)
            if len(kept_old) < config.min_old_points:
                stats["old_detached_too_few"] += len(kept_old)
                kept_old = []
        else:
            stats["old_detached_too_few"] += len(old_pairs)
        # --- Attach.
        for feature_index, point_id in recent_pairs + kept_old:
            if config.truth_check:
                is_old_pair = (feature_index, point_id) in kept_old
                self._record_tie(
                    keyframe, feature_index, point_id, "old" if is_old_pair else "recent",
                    float(np.linalg.norm(
                        projected_by_point[point_id] - keyframe.features.pixels[feature_index]
                    )),
                    tie_kinds.get((feature_index, point_id), "n/a"),
                )  # fmt: skip
            self.map.observe(point_id, keyframe, feature_index)
        stats["attached_recent"] += len(recent_pairs)
        stats["attached_old"] += len(kept_old)

    def _maintain_points(self, keyframe: Keyframe) -> None:
        """M5, after each keyframe, on the points of its neighbourhood (the keyframe and those
        sharing the most points with it, up to the bundle adjustment window):

        1. Counters (points.cull): a point "should have been seen" by this keyframe if it lands
           in the image, in front of the camera, where the measured depth agrees with its own
           (share.depth_agree; not hidden). visible += 1 then, and found += 1 if the keyframe
           actually matched it. A point it matched always counts as visible too.
        2. Cull (points.cull): delete a point seen by only one keyframe once cull_after newer
           keyframes exist (it was never found again), or one that should have been seen by at
           least cull_min_visible keyframes but was matched by fewer than cull_found_ratio of
           them (probably a wrong or unstable corner). Points this keyframe matched are kept:
           they were just confirmed.
        3. Merge (points.merge): two points closer than merge_distance (or a pair the share
           matcher recorded as a duplicate), whose descriptors are at most merge_max_bits apart
           (closest pair of their sightings), and never seen as two features by one keyframe,
           are one corner stored twice: the one seen by more keyframes is kept, the other's
           sightings move to it (Map.merge). Closest pairs first; a point merges once per pass.
        """
        config, stats, intrinsics = self.config.points, self.points_stats, self.intrinsics
        neighbours = [neighbour_id for neighbour_id, _ in self.map.covisible(keyframe)]
        local_keyframes = [keyframe.id, *neighbours[: self.config.ba.window - 1]]
        point_ids = np.array(
            list(dict.fromkeys(
                int(point_id) for keyframe_id in local_keyframes
                for point_id in self.map.keyframes[keyframe_id].point_ids if point_id >= 0
            )),
            int,
        )  # fmt: skip
        if len(point_ids) == 0:
            return

        if config.cull:
            # --- 1. Counters.
            positions = np.array([self.map.points[point_id].position for point_id in point_ids])
            pixels, point_depth = association.project(
                positions, np.linalg.inv(keyframe.camera_to_world), intrinsics
            )
            inside = (
                (point_depth > 0.1)
                & (pixels[:, 0] >= 0) & (pixels[:, 0] < intrinsics.width - 0.5)
                & (pixels[:, 1] >= 0) & (pixels[:, 1] < intrinsics.height - 0.5)
            )  # fmt: skip
            rows = np.clip(np.round(pixels[:, 1]).astype(int), 0, intrinsics.height - 1)
            columns = np.clip(np.round(pixels[:, 0]).astype(int), 0, intrinsics.width - 1)
            measured = keyframe.depth[rows, columns]
            not_hidden = (measured > 0) & (
                np.abs(measured - point_depth) <= self.config.share.depth_agree * point_depth
            )
            should_see = inside & not_hidden
            for index, point_id in enumerate(point_ids.tolist()):
                point = self.map.points[point_id]
                matched = keyframe.id in point.sightings
                if should_see[index] or matched:
                    point.visible += 1
                if matched:
                    point.found += 1
            # --- 2. Cull.
            for point_id in point_ids.tolist():
                point = self.map.points[point_id]
                if keyframe.id in point.sightings:  # just confirmed by this keyframe
                    continue
                if len(point.sightings) <= 1 and keyframe.id - point.born >= config.cull_after:
                    self.map.remove_point(point_id)
                    stats["culled_lonely"] += 1
                elif (
                    point.visible >= config.cull_min_visible
                    and point.found < config.cull_found_ratio * point.visible
                ):
                    self.map.remove_point(point_id)
                    stats["culled_rarely_found"] += 1
            point_ids = np.array([p for p in point_ids.tolist() if p in self.map.points], int)

        if config.merge and len(point_ids) >= 2:
            # --- 3. Merge: candidate pairs, closest first.
            positions = np.array([self.map.points[point_id].position for point_id in point_ids])
            first, second, distance = association.radius_pairs(positions, config.merge_distance)
            candidates = [
                (float(gap), int(point_ids[a]), int(point_ids[b]))
                for a, b, gap in zip(first, second, distance, strict=True)
            ]
            # pairs the share matcher found tied for one feature (share.duplicate_distance)
            local = set(point_ids.tolist())
            for point_a, point_b in list(self.duplicate_candidates):
                if point_a in local and point_b in local:
                    gap = np.linalg.norm(
                        self.map.points[point_a].position - self.map.points[point_b].position
                    )
                    candidates.append((float(gap), point_a, point_b))
                    del self.duplicate_candidates[(point_a, point_b)]
            candidates.sort()
            merged_now = set()
            for _, point_a, point_b in candidates:
                if point_a in merged_now or point_b in merged_now:
                    continue
                if point_a not in self.map.points or point_b not in self.map.points:
                    continue
                sightings_a = self.map.points[point_a].sightings
                sightings_b = self.map.points[point_b].sightings
                if sightings_a.keys() & sightings_b.keys():  # one keyframe sees both: two corners
                    stats["merge_rejected_shared"] += 1
                    continue
                descriptors_a = np.array(
                    [self.map.keyframes[k].features.descriptors[f] for k, f in sightings_a.items()]
                )
                descriptors_b = np.array(
                    [self.map.keyframes[k].features.descriptors[f] for k, f in sightings_b.items()]
                )
                closest_bits = association.pair_bits(
                    np.repeat(descriptors_a, len(descriptors_b), axis=0),
                    np.tile(descriptors_b, (len(descriptors_a), 1)),
                ).min()
                if closest_bits > config.merge_max_bits:
                    stats["merge_rejected_look"] += 1
                    continue
                # keep the point seen by more keyframes (tie: the older id)
                keep, drop = (
                    (point_a, point_b)
                    if (len(sightings_a), -point_a) >= (len(sightings_b), -point_b)
                    else (point_b, point_a)
                )
                self.map.merge(keep, drop)
                merged_now.update((point_a, point_b))
                stats["merged"] += 1

    def _record_tie(
        self, keyframe: Keyframe, feature_index: int, point_id: int, source: str,
        pixel_distance: float, tie: str,
    ) -> None:  # fmt: skip
        """share.truth_check: remember a new sighting, before it is added, with the point's
        first sighting. run_slam lifts both features to 3D with the TRUE poses: if they are the
        same physical point, the two 3D positions agree (up to depth noise)."""
        sightings = self.map.points[point_id].sightings
        first_keyframe = min(sightings)
        self.tie_records.append(
            {
                "keyframe": keyframe.id, "feature": feature_index,
                "first_keyframe": first_keyframe, "first_feature": sightings[first_keyframe],
                "source": source, "pixel_distance": pixel_distance, "tie": tie,
            }
        )  # fmt: skip

    # ------------------------------------------------------------------ match by position

    def _visible_with_descriptors(self, point_ids, positions, camera_centre):
        """Which points some camera saw from within share.max_angle_deg of `camera_centre`'s
        direction, and for those, the descriptor from the camera with the closest angle
        (ORB descriptors change with the viewpoint). Returns (mask, descriptors of the
        visible points). All sightings at once, as array operations."""
        sighting_point, sighting_keyframe, sighting_feature = [], [], []
        for point_index, point_id in enumerate(point_ids.tolist()):
            for keyframe_id, feature_index in self.map.points[point_id].sightings.items():
                sighting_point.append(point_index)
                sighting_keyframe.append(keyframe_id)
                sighting_feature.append(feature_index)
        if not sighting_point:
            return np.zeros(len(point_ids), bool), np.zeros((0, 32), np.uint8)
        sighting_point = np.array(sighting_point)
        sighting_keyframe = np.array(sighting_keyframe)
        sighting_feature = np.array(sighting_feature)
        camera_centres = np.array([other.camera_to_world[:3, 3] for other in self.map.keyframes])
        to_us = camera_centre - positions
        to_us /= np.maximum(np.linalg.norm(to_us, axis=1, keepdims=True), 1e-9)
        to_other = camera_centres[sighting_keyframe] - positions[sighting_point]
        cos_angle = (to_us[sighting_point] * to_other).sum(1) / np.maximum(
            np.linalg.norm(to_other, axis=1), 1e-9
        )
        # per point, the sighting with the largest cosine: sort by point, then cosine
        order = np.lexsort((-cos_angle, sighting_point))
        first = order[np.r_[True, sighting_point[order][1:] != sighting_point[order][:-1]]]
        best_cos = np.full(len(point_ids), -2.0)
        best_cos[sighting_point[first]] = cos_angle[first]
        best_sighting = np.zeros(len(point_ids), int)
        best_sighting[sighting_point[first]] = first
        visible = best_cos >= np.cos(np.radians(self.config.share.max_angle_deg))
        chosen = best_sighting[visible]
        descriptors = np.array(
            [
                self.map.keyframes[keyframe_id].features.descriptors[feature_index]
                for keyframe_id, feature_index in zip(
                    sighting_keyframe[chosen], sighting_feature[chosen], strict=True
                )
            ],
            np.uint8,
        ).reshape(-1, 32)
        return visible, descriptors

    def _associate(
        self, point_ids, positions, descriptors, pixels, point_depth, features, feature_pool,
        depth_image, window, require_depth,
    ):  # fmt: skip
        """Match points (already projected: pixels, depth) to the features in feature_pool.

        Kept: points in front of the camera and inside the image; whose measured depth at
        their pixel agrees with theirs within share.depth_agree (where there is none: kept
        only if not require_depth); then pairs within `window` px whose descriptors differ by
        at most share.max_hamming bits, scored bits + bits_per_px * pixels, mutual best, near
        ties between two different corners dropped (association.choose_pairs).
        Returns (pairs [(feature index, point id)], pixel distance and descriptor bits per
        pair, duplicate point-id pairs, counts)."""
        config, intrinsics = self.config.share, self.intrinsics
        inside = (
            (point_depth > 0.1)
            & (pixels[:, 0] >= 0) & (pixels[:, 0] < intrinsics.width - 0.5)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < intrinsics.height - 0.5)
        )  # fmt: skip
        rows = np.clip(np.round(pixels[:, 1]).astype(int), 0, intrinsics.height - 1)
        columns = np.clip(np.round(pixels[:, 0]).astype(int), 0, intrinsics.width - 1)
        measured = depth_image[rows, columns]
        agrees = np.abs(measured - point_depth) <= config.depth_agree * point_depth
        depth_ok = np.where(measured > 0, agrees, not require_depth)
        usable = np.flatnonzero(inside & depth_ok)
        counts = {"in_view": int(inside.sum()), "depth_rejected": int((inside & ~depth_ok).sum())}
        pair_point, pair_feature, distance = association.window_pairs(
            pixels[usable], features.pixels[feature_pool], window
        )
        pair_point = usable[pair_point]
        bits = association.pair_bits(
            descriptors[pair_point], features.descriptors[feature_pool[pair_feature]]
        )
        look_alike = bits <= config.max_hamming
        counts["pairs_in_window"] = len(bits)
        counts["pairs_look_alike"] = int(look_alike.sum())
        pair_point, pair_feature = pair_point[look_alike], pair_feature[look_alike]
        distance, bits = distance[look_alike], bits[look_alike]
        score = bits + config.bits_per_px * distance
        kept, duplicate_indices, choice_counts = association.choose_pairs(
            pair_point, pair_feature, score, positions,
            config.tie_margin, config.duplicate_distance,
        )  # fmt: skip
        counts.update(choice_counts)
        pairs = [(int(feature_pool[pair_feature[k]]), int(point_ids[pair_point[k]])) for k in kept]
        duplicates = [(int(point_ids[a]), int(point_ids[b])) for a, b in duplicate_indices]
        return pairs, distance[kept], bits[kept], duplicates, counts

    def _pose_from_matches(
        self, world_to_camera, pairs, features, keyframe=None, use_voxel_map=False
    ):  # fmt: skip
        """Pose (world -> camera) re-solved from matched points (refine_pose_with_depth), or
        with the voxel-map surface as well (association.joint_refine, share.joint_voxel),
        plus which pairs agree with it (error within ba.chi2)."""
        ba_config, scale = self.config.ba, self.config.orb.scale_factor
        feature_indices = np.array([feature_index for feature_index, _ in pairs])
        world_points = np.array([self.map.points[point_id].position for _, point_id in pairs])
        matched = features.subset(feature_indices)
        if use_voxel_map and len(self.mapper.volume.codes) > 0:
            pose = association.joint_refine(
                world_to_camera, world_points, matched, self.intrinsics,
                ba_config.baseline, scale, ba_config.chi2,
                self.mapper.volume, self.mapper.scan(keyframe), self.mapper.min_weight,
                self.config.share.surface_sigma, self.config.map.icp_huber,
                **self.noise_model,
            )  # fmt: skip
        else:
            pose, _ = refine_pose_with_depth(
                world_to_camera, world_points, matched, self.intrinsics,
                ba_config.baseline, scale, ba_config.chi2, **self.noise_model,
            )  # fmt: skip
        _, _, squared_error, behind = stereo_residuals(
            pose, world_points, matched, self.intrinsics, ba_config.baseline, scale,
            **self.noise_model,
        )  # fmt: skip
        return pose, ~behind & (squared_error <= ba_config.chi2)

    def _share_icp(self, keyframe: Keyframe, voxel_link: dict | None) -> None:
        """share.matcher = icp: old points get a drift correction first, then match -> correct
        -> match again in a small window (feature-aware ICP).

        Recent points (seen by a keyframe in the last old_after) carry no drift: they are
        projected with the keyframe's pose. Old points carry the drift built up since they
        were made: they are projected with a corrected pose,
          - start: the voxel-map alignment of this keyframe if it was accepted (it measures
            exactly that drift, against the settled map), else a pose solved from confident
            old matches in the wide window (search_px; at most confident_bits apart, mutual,
            not tied), else no correction;
          - each round: match all points in window_px, re-solve the old-point pose from the
            old matches (joint_voxel: together with the voxel-map surface), repeat while it
            still moves (at most `rounds`).
        Old matches are finally kept only if they agree with that pose and at least
        min_old_points do (the guard). Each keyframe's drift estimate is recorded.
        """
        config, stats = self.config.share, self.share_stats
        features = keyframe.features
        free_features = np.flatnonzero(keyframe.point_ids < 0)
        point_ids = np.array(
            [point_id for point_id, point in self.map.points.items()
             if keyframe.id not in point.sightings],
            int,
        )  # fmt: skip
        if len(free_features) == 0 or len(point_ids) == 0:
            return
        world_to_camera = np.linalg.inv(keyframe.camera_to_world)
        positions = np.array([self.map.points[point_id].position for point_id in point_ids])
        # rough cut before the per-sighting work: in front and near the image (wide margin)
        pixels, point_depth = association.project(positions, world_to_camera, self.intrinsics)
        margin = config.search_px
        near_view = (
            (point_depth > 0.1)
            & (pixels[:, 0] > -margin) & (pixels[:, 0] < self.intrinsics.width + margin)
            & (pixels[:, 1] > -margin) & (pixels[:, 1] < self.intrinsics.height + margin)
        )  # fmt: skip
        point_ids, positions = point_ids[near_view], positions[near_view]
        visible, descriptors = self._visible_with_descriptors(
            point_ids, positions, keyframe.camera_to_world[:3, 3]
        )
        stats["angle"] += int((~visible).sum())
        point_ids, positions = point_ids[visible], positions[visible]
        if len(point_ids) == 0:
            return
        oldest_recent = keyframe.id - config.old_after
        is_old = np.array(
            [max(self.map.points[point_id].sightings) < oldest_recent for point_id in point_ids]
        )
        use_voxel_map = config.joint_voxel and self.mapper is not None

        def match_with(world_to_camera_old, window, only_old=False, confident=False):
            """Project recent points with the keyframe pose and old ones with the corrected
            pose, then match."""
            pixels = np.zeros((len(point_ids), 2))
            depth = np.zeros(len(point_ids))
            for selected, pose in ((~is_old, world_to_camera), (is_old, world_to_camera_old)):
                if selected.any():
                    pixels[selected], depth[selected] = association.project(
                        positions[selected], pose, self.intrinsics
                    )
            keep = is_old if only_old else np.ones(len(point_ids), bool)
            subset = np.flatnonzero(keep)
            pairs, distances, bits, duplicates, counts = self._associate(
                point_ids[subset], positions[subset], descriptors[subset], pixels[subset],
                depth[subset], features, free_features, keyframe.depth, window, True,
            )  # fmt: skip
            if confident:  # only very similar descriptors start the correction
                chosen = np.flatnonzero(bits <= config.confident_bits)
                pairs, distances = [pairs[k] for k in chosen], distances[chosen]
            return pairs, distances, duplicates, counts

        # --- Start: drift correction for old points.
        world_to_camera_old, source = world_to_camera, "none"
        if voxel_link is not None:
            world_to_camera_old, source = np.linalg.inv(voxel_link["camera_to_world"]), "voxel"
        elif is_old.sum() >= config.min_old_points:
            confident_pairs, _, _, _ = match_with(
                world_to_camera, config.search_px, only_old=True, confident=True
            )
            if len(confident_pairs) >= config.min_old_points:
                pose, agree = self._pose_from_matches(world_to_camera, confident_pairs, features)
                if agree.sum() >= config.min_old_points:
                    world_to_camera_old, source = pose, "features"
        stats[f"drift_from_{source}"] += 1

        # --- Rounds: match in the small window, re-solve the old-point pose, repeat.
        for _ in range(max(1, config.rounds)):
            stats["icp_rounds"] += 1
            pairs, distances, duplicates, counts = match_with(world_to_camera_old, config.window_px)
            old_pairs = [
                pair for pair in pairs if max(self.map.points[pair[1]].sightings) < oldest_recent
            ]
            if len(old_pairs) < config.min_old_points:
                break
            pose, _ = self._pose_from_matches(
                world_to_camera_old, old_pairs, features, keyframe, use_voxel_map
            )
            distance_moved, angle_moved = pose_change(
                np.linalg.inv(world_to_camera_old), np.linalg.inv(pose)
            )
            world_to_camera_old = pose
            if distance_moved < 1e-3 and angle_moved < 0.05:  # settled
                break
        for key in ("pairs_in_window", "pairs_look_alike", "not_mutual", "ties_duplicate",
                    "ties_skipped"):  # fmt: skip
            stats[key] += counts.get(key, 0)
        stats["depth_disagree"] += counts.get("depth_rejected", 0)
        stats["in_view"] += counts.get("in_view", 0)
        drift_distance, drift_angle = pose_change(
            keyframe.camera_to_world, np.linalg.inv(world_to_camera_old)
        )
        self.share_drift.append(
            {"keyframe": keyframe.id, "source": source,
             "drift_cm": drift_distance * 100, "drift_deg": drift_angle}
        )  # fmt: skip

        # --- Guard: old matches must agree with the old-point pose, and enough of them.
        distance_of = dict(zip(pairs, distances.tolist(), strict=True))
        is_old_pair = {
            pair: max(self.map.points[pair[1]].sightings) < oldest_recent for pair in pairs
        }
        recent_pairs = [pair for pair in pairs if not is_old_pair[pair]]
        old_pairs = [pair for pair in pairs if is_old_pair[pair]]
        kept_old = []
        if len(old_pairs) >= config.min_old_points:
            feature_indices = np.array([feature_index for feature_index, _ in old_pairs])
            world_points = np.array(
                [self.map.points[point_id].position for _, point_id in old_pairs]
            )
            ba_config, scale = self.config.ba, self.config.orb.scale_factor
            _, _, squared_error, behind = stereo_residuals(
                world_to_camera_old, world_points, features.subset(feature_indices),
                self.intrinsics, ba_config.baseline, scale, **self.noise_model,
            )  # fmt: skip
            agree = ~behind & (squared_error <= ba_config.chi2)
            kept_old = [pair for pair, ok in zip(old_pairs, agree, strict=True) if ok]
            stats["old_detached_error"] += len(old_pairs) - len(kept_old)
            if len(kept_old) < config.min_old_points:
                stats["old_detached_too_few"] += len(kept_old)
                kept_old = []
        else:
            stats["old_detached_too_few"] += len(old_pairs)
        for point_a, point_b in duplicates:
            self.duplicate_candidates[(min(point_a, point_b), max(point_a, point_b))] = "duplicate"

        # --- Attach.
        for feature_index, point_id in recent_pairs + kept_old:
            pair = (feature_index, point_id)
            if config.truth_check:
                self._record_tie(
                    keyframe, feature_index, point_id, "old" if is_old_pair[pair] else "recent",
                    float(distance_of[pair]), "n/a",
                )  # fmt: skip
            distance = distance_of[pair]
            band = next(name for name, limit in PIXEL_BANDS if distance < limit)
            stats[f"attached_{band}px"] += 1
            self.map.observe(point_id, keyframe, feature_index)
        stats["attached_recent"] += len(recent_pairs)
        stats["attached_old"] += len(kept_old)

    def _track_projection(self, features: Features, depth, predicted_pose: np.ndarray):
        """tracker.track_by_projection (M3): this frame's pose from the local map by position.

        Local map: the map points of the current keyframe and its best neighbours (sharing
        the most points with it, up to the bundle adjustment window). Two rounds:
          1. project them with the predicted pose; match within projection_wide_px (the
             prediction can be several pixels off when the camera speeds up or turns);
             re-solve the pose (refine_pose_with_depth: pixel + depth, Huber);
          2. project again with that pose; match within projection_narrow_px; re-solve.
        The matches that agree with the final pose (error within ba.chi2) are the inliers.
        Same contract as _track_pnp: (camera_to_world, matched_points, inliers) or
        (None, [], 0), in which case process() falls back to _track_pnp."""
        stats = self.projection_stats
        stats["tried"] += 1
        keyframe = self.current_keyframe
        neighbour_ids = [neighbour_id for neighbour_id, _ in self.map.covisible(keyframe)]
        local_keyframes = [keyframe.id, *neighbour_ids[: self.config.ba.window - 1]]
        point_ids = np.array(
            list(dict.fromkeys(
                int(point_id) for keyframe_id in local_keyframes
                for point_id in self.map.keyframes[keyframe_id].point_ids if point_id >= 0
            )),
            int,
        )  # fmt: skip
        if len(point_ids) < self.config.orb.min_inliers:
            stats["few_points"] += 1
            return None, [], 0
        positions = np.array([self.map.points[point_id].position for point_id in point_ids])
        visible, descriptors = self._visible_with_descriptors(
            point_ids, positions, predicted_pose[:3, 3]
        )
        point_ids, positions = point_ids[visible], positions[visible]
        all_features = np.arange(len(features.pixels))
        world_to_camera = np.linalg.inv(predicted_pose)
        pairs, agree = [], np.zeros(0, bool)
        for window in (self.tracker_config.projection_wide_px,
                       self.tracker_config.projection_narrow_px):  # fmt: skip
            pixels, point_depth = association.project(positions, world_to_camera, self.intrinsics)
            pairs, _, _, _, _ = self._associate(
                point_ids, positions, descriptors, pixels, point_depth, features, all_features,
                depth, window, False,
            )  # fmt: skip
            if len(pairs) < self.config.orb.min_inliers:
                stats["few_matches"] += 1
                return None, [], 0
            world_to_camera, agree = self._pose_from_matches(world_to_camera, pairs, features)
        inliers = int(agree.sum())
        if inliers < self.config.orb.min_inliers:
            stats["few_inliers"] += 1
            return None, [], 0
        camera_to_world = np.linalg.inv(world_to_camera)
        if not self._plausible(camera_to_world, predicted_pose):
            stats["jump"] += 1
            return None, [], 0
        stats["ok"] += 1
        matched_points = [pair for pair, ok in zip(pairs, agree, strict=True) if ok]
        return camera_to_world, matched_points, inliers

    def _pairs_descriptor(self, keyframe, point_ids, projected, positions, free_features):
        """First matcher (share.matcher = descriptor): for each point, the free feature with the
        closest descriptor within search_px; best pairs first, each feature used once.
        Returns [(feature index in keyframe, point id)]."""
        config, stats = self.config.share, self.share_stats
        # --- 2. Seen from a similar angle; the descriptor of the closest-angle camera.
        camera_centre = keyframe.camera_to_world[:3, 3]
        max_cos = np.cos(np.radians(config.max_angle_deg))
        keep, descriptors = [], []
        for index, point_id in enumerate(point_ids.tolist()):
            to_us = camera_centre - positions[index]
            to_us /= np.linalg.norm(to_us)
            best_cos, best_descriptor = -2.0, None
            for keyframe_id, feature_index in self.map.points[point_id].sightings.items():
                other = self.map.keyframes[keyframe_id]
                to_other = other.camera_to_world[:3, 3] - positions[index]
                cos_angle = to_us @ to_other / max(np.linalg.norm(to_other), 1e-9)
                if cos_angle > best_cos:
                    best_cos = cos_angle
                    best_descriptor = other.features.descriptors[feature_index]
            if best_cos >= max_cos:
                keep.append(index)
                descriptors.append(best_descriptor)
        stats["angle"] += len(point_ids) - len(keep)
        if not keep:
            return []
        point_ids, projected = point_ids[keep], projected[keep]
        # --- 4. Close in the image AND similar-looking; best pairs first, each used once.
        pixel_distance = np.linalg.norm(
            projected[:, None, :] - keyframe.features.pixels[free_features][None, :, :], axis=2
        )
        descriptor_distance = hamming_distances(
            np.array(descriptors), keyframe.features.descriptors[free_features]
        )
        allowed = (pixel_distance < config.search_px) & (descriptor_distance <= config.max_hamming)
        score = np.where(allowed, descriptor_distance, np.inf)
        best_feature = score.argmin(axis=1)
        best_score = score[np.arange(len(point_ids)), best_feature]
        taken, pairs = set(), []  # (feature index in keyframe, point id)
        for point_index in np.argsort(best_score, kind="stable"):
            feature_index = int(free_features[best_feature[point_index]])
            if not np.isfinite(best_score[point_index]) or feature_index in taken:
                continue
            taken.add(feature_index)
            pairs.append((feature_index, int(point_ids[point_index])))
        stats["no_feature_near"] += len(point_ids) - len(pairs)
        return pairs

    def _pairs_combined(self, keyframe, point_ids, projected, positions, free_features):
        """Second matcher (share.matcher = combined): look AND location decide together.

        Both are evidence that a feature is a map point: a similar descriptor, and landing where
        the pose says the point should be. So every pair within search_px gets one score,
          score = descriptor bits + bits_per_px * pixels from the expected spot,
        lower is better. A pair is kept only if it is mutual: the point's best feature, and the
        feature's best point. If the feature's runner-up point scores within tie_margin, the
        choice is unsure; what that means depends on the two tied points:
          - close in the map (under duplicate_distance): one corner stored twice. Keep the best,
            record the two as duplicates;
          - far apart, one old and one recent: probably the same corner, stored before and after
            drift moved the map. Keep the best, record them as possible duplicates;
          - far apart, same age: two different corners that look alike (keyboard keys). Skip.
        Recorded duplicates are only candidates; merging them (milestone M5) must check that
        they are never seen as two separate features in one keyframe.
        Returns ([(feature index in keyframe, point id)], {pair: tie kind}).
        """
        config, stats = self.config.share, self.share_stats
        if len(point_ids) == 0:
            return [], {}
        # --- 2. Seen from a similar angle; the descriptor of the closest-angle camera. All
        # sightings of all points in one flat list, so the angles are one array operation.
        sighting_point, sighting_keyframe, sighting_feature = [], [], []
        for point_index, point_id in enumerate(point_ids.tolist()):
            for keyframe_id, feature_index in self.map.points[point_id].sightings.items():
                sighting_point.append(point_index)
                sighting_keyframe.append(keyframe_id)
                sighting_feature.append(feature_index)
        sighting_point = np.array(sighting_point)
        sighting_keyframe = np.array(sighting_keyframe)
        sighting_feature = np.array(sighting_feature)
        camera_centres = np.array([other.camera_to_world[:3, 3] for other in self.map.keyframes])
        to_us = keyframe.camera_to_world[:3, 3] - positions
        to_us /= np.linalg.norm(to_us, axis=1, keepdims=True)
        to_other = camera_centres[sighting_keyframe] - positions[sighting_point]
        cos_angle = (to_us[sighting_point] * to_other).sum(1) / np.maximum(
            np.linalg.norm(to_other, axis=1), 1e-9
        )
        # per point, its sighting with the largest cosine (smallest angle): sort by point,
        # then by cosine (largest first), and take the first entry of each point
        order = np.lexsort((-cos_angle, sighting_point))
        first = order[np.r_[True, sighting_point[order][1:] != sighting_point[order][:-1]]]
        best_cos = np.full(len(point_ids), -2.0)
        best_cos[sighting_point[first]] = cos_angle[first]
        best_sighting = np.zeros(len(point_ids), int)
        best_sighting[sighting_point[first]] = first
        visible = best_cos >= np.cos(np.radians(config.max_angle_deg))
        stats["angle"] += int((~visible).sum())
        if not visible.any():
            return [], {}
        point_ids, projected, positions = point_ids[visible], projected[visible], positions[visible]
        best_sighting = best_sighting[visible]
        descriptors = np.array(
            [
                self.map.keyframes[keyframe_id].features.descriptors[feature_index]
                for keyframe_id, feature_index in zip(
                    sighting_keyframe[best_sighting], sighting_feature[best_sighting], strict=True
                )
            ]
        )
        # old = seen only by keyframes at least old_after back (same rule as the guard)
        oldest_recent = keyframe.id - config.old_after
        is_old = np.array(
            [max(self.map.points[point_id].sightings) < oldest_recent for point_id in point_ids]
        )

        # --- 4a. Candidate pairs: only those within search_px (not every point x feature).
        feature_pixels = keyframe.features.pixels[free_features]
        pixel_distance = np.linalg.norm(projected[:, None, :] - feature_pixels[None, :, :], axis=2)
        pair_point, pair_feature = np.nonzero(pixel_distance < config.search_px)
        stats["no_feature_in_window"] += len(point_ids) - len(np.unique(pair_point))
        if len(pair_point) == 0:
            return [], {}
        # descriptor bits that differ, per pair: XOR the 32 bytes, count the 1 bits
        differing = np.bitwise_xor(
            descriptors[pair_point], keyframe.features.descriptors[free_features][pair_feature]
        )
        descriptor_bits = POPCOUNT[differing].sum(1).astype(float)
        look_alike = descriptor_bits <= config.max_hamming
        stats["pairs_in_window"] += len(pair_point)
        stats["pairs_look_alike"] += int(look_alike.sum())
        pair_point, pair_feature = pair_point[look_alike], pair_feature[look_alike]
        pair_distance = pixel_distance[pair_point, pair_feature]
        score = descriptor_bits[look_alike] + config.bits_per_px * pair_distance
        if len(score) == 0:
            return [], {}

        # --- 4b. Mutual best, then the near-tie rules.
        def best_by(group: np.ndarray):
            """Pairs sorted by `group`, then score; plus where each group starts (its best)."""
            order = np.lexsort((score, group))
            starts = np.r_[True, group[order][1:] != group[order][:-1]]
            return order, starts

        order, starts = best_by(pair_point)
        best_pair_of_point = dict(
            zip(pair_point[order[starts]].tolist(), order[starts].tolist(), strict=True)
        )
        order, starts = best_by(pair_feature)
        best_pair_of_feature = {}
        runner_up_of_feature = {}
        group_start = np.flatnonzero(starts)
        group_end = np.r_[group_start[1:], len(order)]
        for start, end in zip(group_start.tolist(), group_end.tolist(), strict=True):
            feature_column = int(pair_feature[order[start]])
            best_pair_of_feature[feature_column] = int(order[start])
            if end - start > 1:
                runner_up_of_feature[feature_column] = int(order[start + 1])

        pairs, tie_kinds = [], {}
        for feature_column, pair_index in best_pair_of_feature.items():
            point_index = int(pair_point[pair_index])
            if best_pair_of_point[point_index] != pair_index:  # not the point's best feature
                stats["not_mutual"] += 1
                continue
            tie = "clear"
            runner_up = runner_up_of_feature.get(feature_column)
            if runner_up is not None and score[runner_up] - score[pair_index] < config.tie_margin:
                other_index = int(pair_point[runner_up])
                apart = np.linalg.norm(positions[point_index] - positions[other_index])
                if apart < config.duplicate_distance:
                    tie = "duplicate"
                elif is_old[point_index] != is_old[other_index]:
                    tie = "drift_copy"
                else:
                    stats["ties_skipped"] += 1
                    continue
                stats[f"ties_{tie}"] += 1
                point_a, point_b = int(point_ids[point_index]), int(point_ids[other_index])
                self.duplicate_candidates[(min(point_a, point_b), max(point_a, point_b))] = tie
            pair = (int(free_features[feature_column]), int(point_ids[point_index]))
            pairs.append(pair)
            tie_kinds[pair] = tie
            # where accepted pairs landed relative to the expected spot
            distance = pair_distance[pair_index]
            band = next(name for name, limit in PIXEL_BANDS if distance < limit)
            stats[f"attached_{band}px"] += 1
        return pairs, tie_kinds

    def _fuse_points(self, keyframe: Keyframe, other: Keyframe) -> None:
        """Features of keyframe that match a map point of `other` by descriptor AND project
        within fuse_px of where that point lands in keyframe become sightings of that point."""
        # Candidates: features of keyframe still without a point, vs. other's features that
        # have one. Match them by descriptor (looks alike).
        free_features = np.flatnonzero(keyframe.point_ids < 0)
        other_has_point = np.flatnonzero(other.point_ids >= 0)
        free_matched, other_matched = match(
            keyframe.features.descriptors[free_features],
            other.features.descriptors[other_has_point],
            self.config.orb.ratio,
        )
        if len(free_matched) == 0:
            return
        world_to_camera = np.linalg.inv(keyframe.camera_to_world)
        for feature_index, point_id in zip(
            free_features[free_matched], other.point_ids[other_has_point[other_matched]],
            strict=True,
        ):  # fmt: skip
            # the point may be gone (outlier) or already seen by keyframe via another feature
            point = self.map.points.get(int(point_id))
            if point is None or keyframe.id in point.sightings:
                continue
            # Geometric check: project the point into keyframe; it must be in front of the
            # camera and land close to the matched feature (looks alike AND is in the right
            # place).
            camera_point = world_to_camera[:3, :3] @ point.position + world_to_camera[:3, 3]
            if camera_point[2] <= 0:
                continue
            intrinsics = self.intrinsics
            projected = np.array(
                [intrinsics.fx * camera_point[0], intrinsics.fy * camera_point[1]]
            ) / camera_point[2] + [intrinsics.cx, intrinsics.cy]
            pixel_distance = np.linalg.norm(projected - keyframe.features.pixels[feature_index])
            if pixel_distance < self.tracker_config.fuse_px:
                self.map.observe(int(point_id), keyframe, int(feature_index))

    # ------------------------------------------------------------------ map reuse

    def _revisit(self, keyframe: Keyframe) -> list[int]:
        """Light loop closure: find old keyframes that should see what keyframe sees, reuse
        their points.

        1. Candidates: older keyframes (not among the recent ones, not already sharing points
           with keyframe) whose camera is within max_distance and looks within max_angle_deg.
        2. Match by projection: each old point is projected into keyframe with its current pose
           and paired with the closest-looking feature within search_px (drift moves it a
           little).
        3. Geometric check: solve keyframe's pose from those old points (RANSAC). Enough
           inliers and a small correction (a look-alike place elsewhere would need a large
           one) = accepted.
        4. Snap keyframe onto the old map, and merge: a feature that already has a recent point
           gets that point merged into the old one, so recent keyframes are tied to the old map
           too. Bundle adjustment then optimizes keyframe together with the old keyframes.
        """
        reuse_config = self.config.reuse
        # --- 1. Candidates: old keyframes near this camera and looking the same way.
        centre = keyframe.camera_to_world[:3, 3]  # camera position
        viewing_direction = keyframe.camera_to_world[:3, 2]  # camera's z axis
        # keyframes already sharing points with this one are tied to it already
        already_linked = {neighbour_id for neighbour_id, _ in self.map.covisible(keyframe)}
        candidates = []
        # the most recent keyframes are skipped: they are not a "revisit"
        old_count = max(0, keyframe.id - reuse_config.skip_recent)
        for old in self.map.keyframes[:old_count]:
            if old.id in already_linked:
                continue
            distance = np.linalg.norm(old.camera_to_world[:3, 3] - centre)
            cos_angle = np.clip(old.camera_to_world[:3, 2] @ viewing_direction, -1, 1)
            angle = np.degrees(np.arccos(cos_angle))
            if distance < reuse_config.max_distance and angle < reuse_config.max_angle_deg:
                candidates.append((distance, old.id))
        used = []
        # closest candidates first, at most max_keyframes of them
        for _, old_id in sorted(candidates)[: reuse_config.max_keyframes]:
            self.reuse["tried"] += 1
            # --- 2. Match the old keyframe's points with this keyframe's features.
            feature_indices, point_ids = self._match_by_projection(
                keyframe, self.map.keyframes[old_id]
            )
            if len(feature_indices) < reuse_config.min_inliers:
                continue
            # --- 3. Geometric check: where would the camera be according to the old points?
            world_points = np.array([self.map.points[point_id].position for point_id in point_ids])
            world_to_camera, inlier_indices = solve_pnp(
                world_points, keyframe.features.pixels[feature_indices], self.intrinsics,
                self.config.orb.ransac_px, reuse_config.min_inliers,
                np.linalg.inv(keyframe.camera_to_world), self.rng,
            )  # fmt: skip
            if world_to_camera is None:
                continue
            camera_to_world = np.linalg.inv(world_to_camera)
            # The correction must be drift-sized: a large one means a look-alike place.
            distance, angle = pose_change(keyframe.camera_to_world, camera_to_world)
            if distance > reuse_config.max_correction or angle > reuse_config.max_correction_deg:
                continue
            # --- 4. Accepted: move the keyframe onto the old map and tie it to the old points.
            keyframe.camera_to_world = camera_to_world  # snap onto the old map
            for feature_index, point_id in zip(
                feature_indices[inlier_indices].tolist(), point_ids[inlier_indices].tolist(),
                strict=True,
            ):  # fmt: skip
                own_point_id = int(keyframe.point_ids[feature_index])
                if own_point_id >= 0:
                    self.map.merge(point_id, own_point_id)  # recent duplicate -> the old point
                    self.reuse["merged"] += 1
                # the feature has no point yet: just record it as a sighting of the old one
                # (unless an earlier merge removed the point, or keyframe already sees it)
                elif (
                    point_id in self.map.points
                    and keyframe.id not in self.map.points[point_id].sightings
                ):
                    self.map.observe(point_id, keyframe, feature_index)
            self.reuse["accepted"] += 1
            self.reuse["correction_cm"].append(distance * 100)
            used.append(old_id)
        return used

    def _match_by_projection(self, keyframe: Keyframe, old: Keyframe):
        """(feature indices in keyframe, point ids) for old's points that project near a feature
        of keyframe with a similar descriptor; each feature and each point used at most once."""
        reuse_config = self.config.reuse
        intrinsics = self.intrinsics
        no_match = (np.zeros(0, int), np.zeros(0, int))
        # --- The old keyframe's map points that this keyframe doesn't see yet.
        old_features = np.flatnonzero(old.point_ids >= 0)
        point_ids = old.point_ids[old_features]
        not_seen_yet = np.array(
            [keyframe.id not in self.map.points[point_id].sightings for point_id in point_ids],
            bool,
        )
        old_features, point_ids = old_features[not_seen_yet], point_ids[not_seen_yet]
        if len(old_features) == 0 or len(keyframe.features.pixels) == 0:
            return no_match
        # --- Project them into this keyframe with its current (slightly drifted) pose.
        world_points = np.array([self.map.points[point_id].position for point_id in point_ids])
        world_to_camera = np.linalg.inv(keyframe.camera_to_world)
        camera_points = world_points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        safe_depth = np.maximum(camera_points[:, 2], 1e-6)  # avoids dividing by zero
        projected = np.stack(
            [
                intrinsics.fx * camera_points[:, 0] / safe_depth + intrinsics.cx,
                intrinsics.fy * camera_points[:, 1] / safe_depth + intrinsics.cy,
            ],
            1,
        )
        # keep points at least 10 cm in front of the camera that land inside the image
        visible = (
            (camera_points[:, 2] > 0.1)
            & (projected[:, 0] >= 0)
            & (projected[:, 0] < intrinsics.width)
        )
        visible &= (projected[:, 1] >= 0) & (projected[:, 1] < intrinsics.height)
        old_features, point_ids, projected = (
            old_features[visible], point_ids[visible], projected[visible]
        )  # fmt: skip
        if len(old_features) == 0:
            return no_match
        # --- Score every (point, feature) pair: (points, features) tables of how far apart
        # they are in the image and how different they look.
        pixel_distance = np.linalg.norm(
            projected[:, None, :] - keyframe.features.pixels[None, :, :], axis=2
        )
        descriptor_distance = hamming_distances(
            old.features.descriptors[old_features], keyframe.features.descriptors
        )
        # A pair is allowed only if close in the image AND similar-looking; its score is
        # the descriptor distance (lower = better), infinite when not allowed.
        close_enough = (pixel_distance < reuse_config.search_px) & (
            descriptor_distance <= reuse_config.max_hamming
        )
        score = np.where(close_enough, descriptor_distance, np.inf)
        best_feature = score.argmin(axis=1)  # each point's best-looking feature
        best_score = score[np.arange(len(best_feature)), best_feature]

        # --- Assign greedily, best pairs first, so each feature is used at most once.
        taken, matched_features, matched_points = set(), [], []
        for point_index in np.argsort(best_score):  # closest descriptors first
            feature_index = best_feature[point_index]
            if not np.isfinite(best_score[point_index]) or feature_index in taken:
                continue
            taken.add(feature_index)
            matched_features.append(int(feature_index))
            matched_points.append(int(point_ids[point_index]))
        return np.array(matched_features, int), np.array(matched_points, int)
