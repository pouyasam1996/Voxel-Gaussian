"""One growing graph (M7, ba.solver = incremental): every keyframe and point in one solve.

The window solver (local_ba.LocalBA) rebuilds a graph of the newest ~10 keyframes at each
keyframe and solves it from scratch; older keyframes are fixed anchors. After a loop that
means only the newest keyframes move onto the old map, the ones in between keep their drift.

Here a single graph holds the whole map and grows: each keyframe adds its pose and its new
measurements, and GTSAM's incremental solver (iSAM2) re-solves only the part of the
problem the new measurements touch. When a loop ties the newest keyframe to old points,
the correction spreads back along every keyframe in between, settled ones included. Local
and global correction become the same solve.

Keeping the graph in line with the map. The map changes outside the solver: bundle
adjustment drops outlier sightings, the share step adds sightings, M5 merges and deletes
points. At every keyframe the graph is compared with the map:
  - a sighting in the map without a factor gets one (a stereo factor, same noise model as
    the window solver, Huber on top);
  - a factor whose sighting is gone (forgotten, merged away, point deleted) is removed;
  - a point left without any factor gets a very weak prior (10 m), so the solver never
    has a variable nothing constrains (it cannot drop variables, only factors).
Fixed frame: keyframe 0 gets a stiff prior; no other anchors. Each new keyframe also gets a
very weak link (1 m, 0.5 rad) to the previous one, from their current poses: negligible
next to the features, it only keeps a keyframe with almost no features solvable.

Voxel-map pulls (map alignments) are pose priors measured against the map as it was then.
After a loop correction moves that part of the map, an old pull would resist it, so each
pull is removed once ba.map_pull_expiry newer keyframes exist (the expiry rule, item C).

Outliers are checked where the new information is (the new keyframe and its covisible
neighbours, up to ba.window), with the window solver's test; their factors are removed
in a second update.

Bookkeeping (which keyframes, points and factors the solver holds) changes only after a
successful update: if the solver ever fails, it is counted (failed_updates) and nothing is
recorded as added or removed, so the next keyframe tries again from a consistent state.
"""

import time

import gtsam
import numpy as np
from gtsam.symbol_shorthand import L as point_key
from gtsam.symbol_shorthand import X as pose_key

from voxel_gaussian.slam.keyframe import Map
from voxel_gaussian.slam.local_ba import FIXED_POSE_NOISE, LocalBA
from voxel_gaussian.slam.schema import Keyframe

# Only keeps a keyframe with almost no features solvable: 0.5 rad, 1 m (rotation first).
WEAK_LINK_NOISE = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0]))
# Keeps a point without measurements (all its sightings removed) from being unconstrained.
WEAK_POINT_NOISE = gtsam.noiseModel.Isotropic.Sigma(3, 10.0)


class Changes:
    """What one update adds to or removes from the solver; applied only if it succeeds."""

    def __init__(self):
        self.factors = gtsam.NonlinearFactorGraph()
        self.values = gtsam.Values()
        self.pending = []  # per new factor, in order: None / ("sighting", ...) / ("map", ...)
        self.removals = []  # indices of factors to remove
        self.keyframes, self.points, self.weak_points = [], [], []
        self.dropped_sightings, self.dropped_maps = [], []

    def add(self, factor, what=None) -> None:
        self.factors.add(factor)
        self.pending.append(what)


class GlobalBA(LocalBA):
    """Incremental bundle adjustment over the whole map (see the module docstring).

    Same interface and statistics as LocalBA.optimize; reuses its noise models (virtual or
    explicit depth model, voxel-map pull noise) and its depth check."""

    def __init__(self, intrinsics, config, scale_factor, timer=None):
        super().__init__(intrinsics, config, scale_factor, timer)
        parameters = gtsam.ISAM2Params()
        parameters.setRelinearizeThreshold(0.01)  # re-linearize variables that moved this much
        # check for that at every update (the setter's name differs between GTSAM versions)
        if hasattr(parameters, "setRelinearizeSkip"):
            parameters.setRelinearizeSkip(1)
        else:
            parameters.relinearizeSkip = 1
        self.solver = gtsam.ISAM2(parameters)
        self.keyframes_in: set[int] = set()  # keyframes with a pose variable
        self.points_in: set[int] = set()  # points with a variable (ever)
        # (point id, keyframe id) -> (factor index, feature index, factor, information)
        self.sighting_factors: dict[tuple[int, int], tuple] = {}
        self.weak_point_prior: set[int] = set()  # points that got the weak prior
        # keyframe id -> (factor index, factor, keyframe id when added) of its voxel-map pull
        self.map_factors: dict[int, tuple[int, object, int]] = {}
        self.failed_updates = 0

    def optimize(self, slam_map: Map, keyframe: Keyframe, include=(), map_links=None,
                 hold_fixed=()) -> dict:  # fmt: skip
        """Add the new keyframe and every map change since the last call, update, check
        outliers around the new keyframe, write everything back. `include` and `hold_fixed`
        (window-solver anchors and revisit keyframes) have no meaning here: every keyframe is
        in the graph and only keyframe 0 is held."""
        start_time = time.perf_counter()
        config, timer = self.config, self.timer
        map_links = map_links if map_links is not None else {}
        changes = Changes()

        with timer("keyframe.ba.graph"):
            # --- New keyframes (all not yet in the graph: keyframe 0 joins at the first call).
            for new in slam_map.keyframes:
                if new.id in self.keyframes_in:
                    continue
                pose = gtsam.Pose3(new.camera_to_world)
                changes.values.insert(pose_key(new.id), pose)
                if new.id == 0:  # fixes the world frame
                    changes.add(gtsam.PriorFactorPose3(pose_key(0), pose, FIXED_POSE_NOISE))
                else:  # weak link to the previous keyframe, from their current poses
                    previous = slam_map.keyframes[new.id - 1].camera_to_world
                    relative = gtsam.Pose3(np.linalg.inv(previous) @ new.camera_to_world)
                    changes.add(
                        gtsam.BetweenFactorPose3(
                            pose_key(new.id - 1), pose_key(new.id), relative, WEAK_LINK_NOISE
                        )
                    )
                changes.keyframes.append(new.id)
            known_keyframes = self.keyframes_in | set(changes.keyframes)

            # --- Factors whose sighting is gone (outlier, merged away, deleted point).
            touched_points = set()
            for key, (index, feature_index, _, _) in self.sighting_factors.items():
                point_id, keyframe_id = key
                point = slam_map.points.get(point_id)
                if point is None or point.sightings.get(keyframe_id) != feature_index:
                    changes.removals.append(index)
                    changes.dropped_sightings.append(key)
                    touched_points.add(point_id)
            dropping = set(changes.dropped_sightings)

            # --- Sightings without a factor (new keyframe, shared points, merges).
            new_points = set()
            for point_id, point in slam_map.points.items():
                for keyframe_id, feature_index in point.sightings.items():
                    key = (point_id, keyframe_id)
                    has_factor = key in self.sighting_factors and key not in dropping
                    if has_factor or keyframe_id not in known_keyframes:
                        continue
                    if point_id not in self.points_in and point_id not in new_points:
                        changes.values.insert(point_key(point_id), point.position)
                        new_points.add(point_id)
                    factor, information = self._stereo_factor(
                        slam_map, point_id, keyframe_id, feature_index
                    )
                    changes.add(factor, ("sighting", key, feature_index, factor, information))
            changes.points = sorted(new_points)

            # --- Points left without any factor: weak prior so they stay solvable.
            still_measured = {point_id for point_id, _ in self.sighting_factors.keys() - dropping}
            still_measured.update(
                what[1][0] for what in changes.pending if what is not None and what[0] == "sighting"
            )
            self._weak_priors(slam_map, touched_points, still_measured, changes)

            # --- Voxel-map pulls: add the new ones, expire the old ones.
            for keyframe_id, link in map_links.items():
                if keyframe_id in self.map_factors:
                    continue
                noise = self._map_noise(link)
                if noise is None:
                    continue
                factor = gtsam.PriorFactorPose3(
                    pose_key(keyframe_id), gtsam.Pose3(link["camera_to_world"]), noise
                )
                changes.add(factor, ("map", keyframe_id, factor))
            for keyframe_id, (index, _, added_at) in self.map_factors.items():
                if keyframe.id - added_at >= config.map_pull_expiry:
                    changes.removals.append(index)
                    changes.dropped_maps.append(keyframe_id)

        with timer("keyframe.ba.solve"):
            if not self._update(changes, keyframe.id):
                return {}
            estimate = self.solver.calculateEstimate()

        with timer("keyframe.ba.outliers"):
            # Around the new keyframe: it and its most covisible neighbours.
            active = {keyframe.id}
            for neighbour_id, _ in slam_map.covisible(keyframe)[: config.window - 1]:
                active.add(neighbour_id)
            outlier_sightings, checked = [], []
            for key, (_, feature_index, factor, information) in self.sighting_factors.items():
                point_id, keyframe_id = key
                if keyframe_id not in active:
                    continue
                pyramid_level = int(
                    slam_map.keyframes[keyframe_id].features.pyramid_level[feature_index]
                )
                checked.append((factor, point_id, keyframe_id, pyramid_level, information))
                error = factor.unwhitenedError(estimate)
                if information is None:  # same arithmetic as the window solver
                    scaled = error / self.pixel_sigma(pyramid_level)
                    squared = scaled @ scaled
                else:
                    squared = error @ information @ error
                if squared > config.chi2:
                    outlier_sightings.append(key)
            outlier_maps = [
                keyframe_id
                for keyframe_id, (_, factor, _) in self.map_factors.items()
                if 2 * factor.error(estimate) > config.link_chi2
            ]
            if outlier_sightings or outlier_maps:
                second = Changes()
                for key in outlier_sightings:
                    slam_map.forget(*key)  # (point id, keyframe id): the map is the truth
                    second.removals.append(self.sighting_factors[key][0])
                    second.dropped_sightings.append(key)
                for keyframe_id in outlier_maps:
                    second.removals.append(self.map_factors[keyframe_id][0])
                    second.dropped_maps.append(keyframe_id)
                # points that lose their last factor get the weak prior in the same update
                remaining = self.sighting_factors.keys() - set(outlier_sightings)
                self._weak_priors(
                    slam_map,
                    {point_id for point_id, _ in outlier_sightings},
                    {point_id for point_id, _ in remaining},
                    second,
                    estimate,
                )
                if self._update(second, keyframe.id):
                    estimate = self.solver.calculateEstimate()

        if config.depth_check:  # measurement only
            self._depth_check(slam_map, checked, estimate)

        with timer("keyframe.ba.write_back"):
            moved = []
            for keyframe_id in sorted(self.keyframes_in):
                pose = estimate.atPose3(pose_key(keyframe_id)).matrix()
                target = slam_map.keyframes[keyframe_id]
                if not np.array_equal(pose, target.camera_to_world):
                    target.camera_to_world = pose
                    moved.append(keyframe_id)
            for point_id, point in slam_map.points.items():
                if point_id in self.points_in:
                    point.position = np.asarray(estimate.atPoint3(point_key(point_id))).ravel()

        return {
            "window": len(self.keyframes_in),  # keyframes in the graph (all of them)
            "fixed": 1,  # keyframe 0
            "points": len(self.points_in),
            "removed": len(outlier_sightings),  # outlier sightings forgotten
            "link_chi2": float("nan"),  # no dense links in this solver
            "map_links": len(self.map_factors),
            "map_dropped": len(outlier_maps),
            "moved": moved,  # keyframes given new poses: the mapper checks these
            "failed_updates": self.failed_updates,
            "ms": (time.perf_counter() - start_time) * 1000,
        }

    def _stereo_factor(self, slam_map: Map, point_id: int, keyframe_id: int, feature_index: int):
        """Stereo factor of one sighting, same measurement and noise as the window solver;
        returns (factor, information or None)."""
        features = slam_map.keyframes[keyframe_id].features
        u, v = features.pixels[feature_index]
        depth = float(features.depth[feature_index])
        pyramid_level = int(features.pyramid_level[feature_index])
        if self.config.depth_model == "explicit":
            noise, information = self._explicit_noise(pyramid_level, depth)
        else:
            noise, information = self._sighting_noise(pyramid_level), None
        factor = gtsam.GenericStereoFactor3D(
            gtsam.StereoPoint2(u, u - self.focal_times_baseline / depth, v),
            noise,
            pose_key(keyframe_id),
            point_key(point_id),
            self.stereo_calibration,
        )
        return factor, information

    def _weak_priors(self, slam_map, touched_points, still_measured, changes, estimate=None):
        """Weak prior for each touched point no factor measures any more (once per point)."""
        for point_id in sorted(touched_points):
            if point_id in still_measured or point_id in self.weak_point_prior:
                continue
            if point_id not in self.points_in:  # never reached the solver: nothing to hold
                continue
            if point_id in slam_map.points:
                position = slam_map.points[point_id].position
            else:  # deleted from the map: hold it where the solver has it
                if estimate is None:
                    estimate = self.solver.calculateEstimate()
                position = estimate.atPoint3(point_key(point_id))
            changes.add(
                gtsam.PriorFactorPoint3(point_key(point_id), np.asarray(position), WEAK_POINT_NOISE)
            )
            changes.weak_points.append(point_id)

    def _update(self, changes: Changes, newest_id: int) -> bool:
        """One solver update plus ba.incremental_iterations extra ones. On success, record
        everything `changes` added and removed; on a solver error, count it and record
        nothing (the solver did not take the changes). Returns whether it worked."""
        try:
            result = self.solver.update(
                changes.factors, changes.values, factor_indices(changes.removals)
            )
            for _ in range(self.config.incremental_iterations):
                self.solver.update()
        except RuntimeError:
            self.failed_updates += 1
            return False
        self.keyframes_in.update(changes.keyframes)
        self.points_in.update(changes.points)
        self.weak_point_prior.update(changes.weak_points)
        for key in changes.dropped_sightings:
            self.sighting_factors.pop(key, None)
        for keyframe_id in changes.dropped_maps:
            self.map_factors.pop(keyframe_id, None)
        for index, what in zip(list(result.getNewFactorsIndices()), changes.pending, strict=True):
            if what is None:
                continue
            if what[0] == "sighting":
                _, key, feature_index, factor, information = what
                self.sighting_factors[key] = (index, feature_index, factor, information)
            else:  # ("map", keyframe id, factor)
                self.map_factors[what[1]] = (index, what[2], newest_id)
        return True


def factor_indices(indices: list[int]):
    """Factor indices in the container GTSAM's Python update() takes (its own vector type
    where the installed version has one, else a plain list)."""
    container = getattr(gtsam, "FactorIndices", None)
    if container is None:
        return list(indices)
    vector = container()
    add = vector.push_back if hasattr(vector, "push_back") else vector.append
    for index in indices:
        add(int(index))
    return vector
