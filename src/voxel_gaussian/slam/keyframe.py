"""The map: keyframes, map points, and the dense links between consecutive keyframes.

Link  dense alignment between two consecutive keyframes: their relative pose and Open3D's
      6x6 information matrix (which directions the alignment pinned down).
"""

import numpy as np

from voxel_gaussian.slam.schema import Keyframe, MapPoint


class Map:
    """All keyframes, map points and dense links between consecutive keyframes.

    Keyframes and map points point at each other, and both sides must stay in sync:
      - map point -> keyframes:  point.sightings[keyframe_id] = feature index in that keyframe
      - keyframe  -> map points: keyframe.point_ids[feature_index] = point id (-1 = no point)
    Every method that changes a sighting updates both sides.
    """

    def __init__(self):
        # Keyframes are only ever appended, so a keyframe's id is also its index in this list.
        self.keyframes: list[Keyframe] = []
        # Map points by id. Points get deleted (forget / merge), so ids can have gaps;
        # that's why this is a dict and not a list.
        self.points: dict[int, MapPoint] = {}
        # (older keyframe id, newer keyframe id) -> (relative pose, 6x6 information matrix)
        self.links: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        # Counter for new point ids. Never reused, so a deleted point's id can't be mistaken
        # for a new point.
        self._next_point_id = 0

    def add_point(self, position: np.ndarray, keyframe: Keyframe, feature_index: int) -> int:
        """New map point at a world position, seen by one feature of keyframe; returns its id."""
        point_id = self._next_point_id
        self._next_point_id += 1
        # Copy the position: the caller's array may be a row of a larger array it keeps using,
        # and the point must not change when that array does.
        self.points[point_id] = MapPoint(position.copy(), born=keyframe.id)
        # A point always starts with the one sighting that created it.
        self.observe(point_id, keyframe, feature_index)
        return point_id

    def observe(self, point_id: int, keyframe: Keyframe, feature_index: int) -> None:
        """Record that a feature of keyframe is a sighting of the point (both directions)."""
        self.points[point_id].sightings[keyframe.id] = feature_index  # point -> keyframe
        keyframe.point_ids[feature_index] = point_id  # keyframe -> point

    def forget(self, point_id: int, keyframe_id: int) -> None:
        """Remove one sighting (an outlier); a point nobody sees any more is deleted."""
        point = self.points.get(point_id)
        # Nothing to do if the point is already gone or this keyframe doesn't see it.
        if point is None or keyframe_id not in point.sightings:
            return
        # Drop the sighting from the point, and mark that feature of the keyframe as
        # "no point" (-1) using the feature index the sighting pointed at.
        feature_index = point.sightings.pop(keyframe_id)
        self.keyframes[keyframe_id].point_ids[feature_index] = -1
        # A point with no sightings has nothing tying it to any image: delete it.
        if not point.sightings:
            del self.points[point_id]

    def merge(self, keep_id: int, drop_id: int) -> None:
        """Two map points turned out to be the same physical point (e.g. seen again when coming
        back to an area): move the dropped point's sightings to the kept one, delete it."""
        # Merging a point with itself, or with a point that no longer exists, does nothing.
        if keep_id == drop_id or keep_id not in self.points or drop_id not in self.points:
            return
        kept, dropped = self.points[keep_id], self.points.pop(drop_id)
        # The kept point inherits the dropped one's history (points.cull counters).
        kept.born = min(kept.born, dropped.born)
        kept.visible += dropped.visible
        kept.found += dropped.found
        # Hand each of the dropped point's sightings over to the kept point.
        for keyframe_id, feature_index in dropped.sightings.items():
            keyframe = self.keyframes[keyframe_id]
            if keyframe_id in kept.sightings:
                # This keyframe already sees the kept point through another feature. A keyframe
                # may see a point only once, so this feature loses its point instead.
                keyframe.point_ids[feature_index] = -1
            else:
                # Move the sighting: the point now lists this keyframe, and the keyframe's
                # feature now refers to the kept point instead of the dropped one.
                kept.sightings[keyframe_id] = feature_index
                keyframe.point_ids[feature_index] = keep_id

    def remove_point(self, point_id: int) -> None:
        """Delete a map point and every sighting of it (points.cull: an unreliable point)."""
        point = self.points.pop(point_id, None)
        if point is None:
            return
        for keyframe_id, feature_index in point.sightings.items():
            self.keyframes[keyframe_id].point_ids[feature_index] = -1

    def covisible(self, keyframe: Keyframe) -> list[tuple[int, int]]:
        """Other keyframes sharing map points with keyframe: (id, shared count), most first.

        Keyframes that see many of the same points looked at the same part of the scene.
        Local bundle adjustment uses them as the neighbourhood to optimise together, and the
        tracker uses them to find map points to match and keyframes that are already linked.
        """
        shared_counts: dict[int, int] = {}  # other keyframe id -> number of shared points
        # Only features that have a map point (-1 means none).
        for point_id in keyframe.point_ids[keyframe.point_ids >= 0]:
            # Every other keyframe that also sees this point shares one more point with us.
            for other_id in self.points[point_id].sightings:
                if other_id != keyframe.id:
                    shared_counts[other_id] = shared_counts.get(other_id, 0) + 1
        # Most shared points first.
        return sorted(shared_counts.items(), key=lambda item: -item[1])
