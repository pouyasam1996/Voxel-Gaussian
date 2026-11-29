"""Coming back to a mapped area: find the old keyframes that saw the same surface, find the
same points again, and pull the recent part of the trajectory onto the old map.

Why it is needed. Bundle adjustment only joins keyframes that share map points, and points are
shared only through tracking and recent neighbours. After the camera leaves an area and comes
back, it makes new points for the same corners: nothing ties it to the old keyframes, so the
error built up meanwhile stays. This module makes those ties. It replaces the pose-based map
reuse in tracker.py (slam.reuse), which picked candidates by the drifted camera position;
only one of the two may be on.

At each new keyframe:
  1. What it looks at: the voxel blocks its depth image touches (the same test fusion uses),
     at its current, possibly drifted pose. Blocks are 8 voxels = 40 cm wide and the test
     marks blocks within the truncation band (+-20 cm) of the surface, so a few cm of drift
     still names the right blocks. `grow_blocks` widens this for larger drift: a block counts
     as shared if an old keyframe touched it or a neighbour up to `grow_blocks` blocks away.
  2. Who saw that before: the voxel map remembers which fused keyframes touched each block
     (mapper.keyframes_by_block). Old keyframes (not among the last `skip_recent`) sharing at
     least `min_overlap` of this keyframe's blocks, and not already sharing points with it,
     are candidates (most overlap first, at most `max_candidates`).
  3. Same points again: match the keyframe's features with each candidate's map points by
     descriptor (no pose needed), then solve the keyframe's pose from those old 3D points
     (RANSAC). Accepted if enough matches agree on one pose and the correction it implies is
     drift-sized (a look-alike place elsewhere would need a large one). When several
     candidates pass, they must agree with the best one.
  4. Confirmation: a revisit counts only after `confirm` consecutive keyframes passed with the
     same correction (within `agree` / `agree_deg`). One look-alike view can't trigger it.
     Once confirmed, each further keyframe that passes is linked right away; a keyframe that
     fails ends the revisit.
  5. Linking, for every keyframe of the confirmed run: each matched feature now refers to the
     old point; if it had a recent point of its own, that point is merged into the old one, so
     the recent keyframes that saw it are tied to the old map too.
  6. Moving: the correction (old-map pose of the newest keyframe @ inverse of its estimate)
     is applied to all keyframes not yet fused into the voxel map (the recent, still moving
     part) and to the points only they see. Moving them together keeps them consistent with
     each other; bundle adjustment then refines it with the old keyframes held fixed.
     The dense link between the last fused keyframe and the first moved one measured the
     drifted motion; it is stiff and would pull the moved part straight back, so it is
     dropped when the correction is larger than `agree`.

The fused (settled) keyframes are not moved: correcting the whole loop would take a solve
over the whole map, which this module doesn't do (milestone M7).
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.common.config import OrbOdometryConfig, RevisitConfig
from voxel_gaussian.slam.features import match, pose_change, solve_pnp
from voxel_gaussian.slam.keyframe import Map
from voxel_gaussian.slam.schema import Keyframe
from voxel_gaussian.tsdf.volume import encode, world_to_camera


@dataclass
class Sighting:
    """One keyframe that passed the geometric check against the old map."""

    keyframe_id: int
    correction: np.ndarray  # old-map pose @ inverse(estimated pose), world frame
    correction_distance: float  # how far it moves the camera, m
    links: list[tuple[int, int]]  # (feature index in the keyframe, old map point id)
    old_keyframe_ids: list[int]  # candidate keyframes that agreed


@dataclass
class RevisitStats:
    """Counts for results.yaml: how many keyframes got how far, and why candidates failed."""

    checked: int = 0  # keyframes that had at least one candidate
    candidates: int = 0
    few_matches: int = 0  # candidate without enough agreeing matches
    too_large: int = 0  # correction beyond max_correction
    disagree: int = 0  # candidates of one keyframe, or consecutive keyframes, disagreeing
    passed: int = 0  # keyframes with a valid old-map pose
    confirmed: int = 0  # revisits (runs of `confirm` agreeing keyframes)
    linked: int = 0  # keyframes tied to the old map
    points: int = 0  # features tied to an old point
    merged: int = 0  # recent points merged into old ones
    cut_links: int = 0  # dense links across the moved / not-moved boundary dropped
    correction_cm: list[float] = field(default_factory=list)  # per confirmed revisit
    # one entry per confirmed revisit: when it happened and how large, to set against the
    # error-per-frame plot (a good one lowers the error from that frame on)
    events: list[dict] = field(default_factory=list)


class Revisit:
    """Revisit search through the voxel map's block records (see the module docstring)."""

    def __init__(
        self,
        intrinsics: Intrinsics,
        config: RevisitConfig,
        orb: OrbOdometryConfig,
        settle_after: int,
        min_shared_points: int,
        rng: np.random.Generator | None = None,
    ):
        """settle_after: keyframes not yet fused (map.settle_after); min_shared_points: shared
        points that already make two keyframes neighbours (ba.min_shared_points); rng: the
        seeded generator for RANSAC (slam.seed), None = natural order."""
        self.intrinsics, self.config, self.orb = intrinsics, config, orb
        self.settle_after, self.min_shared_points = settle_after, min_shared_points
        self.rng = rng
        self.run: list[Sighting] = []  # consecutive passing keyframes (not yet confirmed)
        self.confirmed = False
        self.stats = RevisitStats()

    def __call__(self, slam_map: Map, mapper, keyframe: Keyframe) -> tuple[list[int], list[int]]:
        """Check keyframe; if a revisit is confirmed, link and move.

        Returns (old keyframes to hold fixed in this keyframe's bundle adjustment, keyframes
        this call moved); both empty if nothing was linked."""
        found = self._check(slam_map, mapper, keyframe)
        if found is None:
            self.run, self.confirmed = [], False
            return [], []
        if self.confirmed:
            return self._apply(slam_map, keyframe, [found])
        if self.run and (
            self.run[-1].keyframe_id != keyframe.id - 1
            or not self._agree(self.run[-1].correction, found.correction)
        ):
            self.stats.disagree += 1
            self.run = []
        self.run.append(found)
        if len(self.run) < self.config.confirm:
            return [], []
        self.confirmed = True
        self.stats.confirmed += 1
        self.stats.correction_cm.append(found.correction_distance * 100)
        self.stats.events.append(
            {
                "keyframe": keyframe.id,
                "frame": keyframe.frame,
                "correction_cm": found.correction_distance * 100,
            }
        )
        run, self.run = self.run, []
        return self._apply(slam_map, keyframe, run)

    # ------------------------------------------------------------------ 1-3: one keyframe

    def _seen_blocks(self, mapper, keyframe: Keyframe) -> np.ndarray:
        """(blocks, neighbours) codes: each block the keyframe's depth touches at its current
        pose (looked up, not fused), with the blocks within `grow_blocks` of it (itself
        included). Without growing, one column: the block itself."""
        volume = mapper.volume
        depth = torch.as_tensor(keyframe.depth, dtype=torch.float32, device=volume.device)
        rotation, translation = world_to_camera(keyframe.camera_to_world, volume.device)
        keys = volume.touched_blocks(depth, rotation, translation, self.intrinsics)  # (M, 3)
        grow = self.config.grow_blocks
        steps = torch.arange(-grow, grow + 1, device=volume.device)
        offsets = torch.stack(torch.meshgrid(steps, steps, steps, indexing="ij"), -1)
        offsets = offsets.reshape(-1, 3)  # (O, 3), O = (2 grow + 1)^3, includes (0, 0, 0)
        neighbours = (keys[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        return encode(neighbours).reshape(len(keys), len(offsets)).cpu().numpy()

    def _candidates(self, slam_map: Map, mapper, keyframe: Keyframe) -> list[int]:
        config = self.config
        block_neighbourhoods = self._seen_blocks(mapper, keyframe)
        if len(block_neighbourhoods) == 0:
            return []
        # For each old keyframe: how many of this keyframe's blocks it touched, or touched a
        # neighbour of (each block counted once per old keyframe).
        overlap_counts: dict[int, int] = {}
        for neighbourhood in block_neighbourhoods.tolist():
            near = set()
            for block_code in neighbourhood:
                near.update(mapper.keyframes_by_block.get(block_code, ()))
            for old_id in near:
                overlap_counts[old_id] = overlap_counts.get(old_id, 0) + 1
        already_linked = {
            other_id
            for other_id, shared in slam_map.covisible(keyframe)
            if shared >= self.min_shared_points
        }
        old_ids = [
            old_id
            for old_id, count in overlap_counts.items()
            if old_id < keyframe.id - config.skip_recent
            and old_id not in already_linked
            and count >= config.min_overlap * len(block_neighbourhoods)
        ]
        return sorted(old_ids, key=lambda old_id: -overlap_counts[old_id])[: config.max_candidates]

    def _check(self, slam_map: Map, mapper, keyframe: Keyframe) -> Sighting | None:
        config, stats = self.config, self.stats
        candidate_ids = self._candidates(slam_map, mapper, keyframe)
        if not candidate_ids:
            return None
        stats.checked += 1
        results = []  # (inliers, found pose, links, candidate id, correction distance)
        for old_id in candidate_ids:
            stats.candidates += 1
            old = slam_map.keyframes[old_id]
            with_point = np.flatnonzero(old.point_ids >= 0)
            indices_new, indices_old = match(
                keyframe.features.descriptors,
                old.features.descriptors[with_point],
                self.orb.ratio,
            )
            if len(indices_new) < config.min_inliers:
                stats.few_matches += 1
                continue
            point_ids = old.point_ids[with_point[indices_old]]
            world_points = np.array([slam_map.points[p].position for p in point_ids])
            world_to_camera_found, inliers = solve_pnp(
                world_points,
                keyframe.features.pixels[indices_new],
                self.intrinsics,
                self.orb.ransac_px,
                config.min_inliers,
                np.linalg.inv(keyframe.camera_to_world),
                self.rng,
            )
            if world_to_camera_found is None:
                stats.few_matches += 1
                continue
            found_pose = np.linalg.inv(world_to_camera_found)
            distance, angle = pose_change(keyframe.camera_to_world, found_pose)
            if distance > config.max_correction or angle > config.max_correction_deg:
                stats.too_large += 1
                continue
            links = list(
                zip(indices_new[inliers].tolist(), point_ids[inliers].tolist(), strict=True)
            )
            results.append((len(inliers), found_pose, links, old_id, distance))
        if not results:
            return None
        results.sort(key=lambda result: -result[0])
        best_pose = results[0][1]
        agreeing = [result for result in results if self._agree(best_pose, result[1])]
        stats.disagree += len(results) - len(agreeing)
        stats.passed += 1
        links = [link for result in agreeing for link in result[2]]
        correction = best_pose @ np.linalg.inv(keyframe.camera_to_world)
        return Sighting(
            keyframe.id, correction, results[0][4], links, [result[3] for result in agreeing]
        )

    def _agree(self, pose_a: np.ndarray, pose_b: np.ndarray) -> bool:
        distance, angle = pose_change(pose_a, pose_b)
        return distance <= self.config.agree and angle <= self.config.agree_deg

    # ------------------------------------------------------------------ 5-6: link and move

    def _apply(
        self, slam_map: Map, newest: Keyframe, run: list[Sighting]
    ) -> tuple[list[int], list[int]]:
        stats = self.stats
        for sighting in run:
            keyframe = slam_map.keyframes[sighting.keyframe_id]
            for feature_index, old_point_id in sighting.links:
                if old_point_id not in slam_map.points:  # deleted meanwhile (outliers)
                    continue
                own_point_id = int(keyframe.point_ids[feature_index])
                if own_point_id == old_point_id:
                    continue
                if own_point_id >= 0:
                    slam_map.merge(old_point_id, own_point_id)  # the recent duplicate goes
                    stats.merged += 1
                elif keyframe.id not in slam_map.points[old_point_id].sightings:
                    slam_map.observe(old_point_id, keyframe, feature_index)
                else:
                    continue
                stats.points += 1
            stats.linked += 1

        # Move the not-yet-fused keyframes, and the points only they see, by the correction.
        last = run[-1]
        correction = last.correction
        first_moving = max(0, newest.id - self.settle_after + 1)
        moving = {keyframe.id for keyframe in slam_map.keyframes[first_moving:]}
        own_points = {int(p) for i in moving for p in slam_map.keyframes[i].point_ids if p >= 0}
        for keyframe_id in moving:
            keyframe = slam_map.keyframes[keyframe_id]
            keyframe.camera_to_world = correction @ keyframe.camera_to_world
        for point_id in own_points:
            point = slam_map.points[point_id]
            if all(i in moving for i in point.sightings):
                point.position = correction[:3, :3] @ point.position + correction[:3, 3]
        if last.correction_distance > self.config.agree:
            crossing = [key for key in slam_map.links if (key[0] in moving) != (key[1] in moving)]
            for key in crossing:
                del slam_map.links[key]
                stats.cut_links += 1
        anchors = sorted({old_id for sighting in run for old_id in sighting.old_keyframe_ids})
        return anchors, sorted(moving)
