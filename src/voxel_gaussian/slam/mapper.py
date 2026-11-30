"""The voxel map built while tracking: fusion of settled keyframes, and alignment to it.

Settled keyframes only. A keyframe is fused once `settle_after` newer keyframes exist, i.e.
once it has left bundle adjustment's window and its pose has stopped changing. Keyframes
still being optimized stay out, so a new keyframe is aligned to a clean reference surface,
not to a second, slightly shifted copy of the same wall made by its own recent neighbours.

Moved keyframes are moved in the map too. If bundle adjustment later corrects a fused
keyframe (e.g. after a revisit), it is removed from the map with the pose it was fused with
and fused again with the new one (TSDFVolume.integrate(remove=True) is exact).

What each keyframe saw. Fusing returns the voxel blocks a keyframe touched; we keep them
per keyframe and as a reverse index (block -> keyframes). That answers "which old keyframes
see what this one sees" by lookup; the revisit search will use it.
"""

import time

import numpy as np
import torch

from voxel_gaussian.common.camera import Intrinsics
from voxel_gaussian.common.config import MapConfig, TSDFConfig
from voxel_gaussian.slam.features import pose_change
from voxel_gaussian.slam.keyframe import Map
from voxel_gaussian.slam.schema import Keyframe
from voxel_gaussian.slam.timing import StageTimer
from voxel_gaussian.slam.tsdf_icp import align
from voxel_gaussian.tsdf.volume import TSDFVolume, encode, world_to_camera


class Mapper:
    """Voxel map of the settled keyframes: fuses them, re-fuses moved ones, aligns new ones."""

    def __init__(
        self,
        intrinsics: Intrinsics,
        tsdf: TSDFConfig,
        config: MapConfig,
        device,
        timer: StageTimer | None = None,
    ):
        # min_weight: a voxel counts as surface only once enough frames have seen it.
        self.intrinsics, self.config, self.min_weight = intrinsics, config, tsdf.min_weight
        self.timer = timer or StageTimer()  # stages "keyframe.mapper.*" (see timing.py)
        self.volume = TSDFVolume.from_config(tsdf, device)  # depth weighting if switched on
        # Depth noise numbers for the map alignment's weights (map.icp_depth_weighting); they
        # apply there whether or not fusion itself is weighted (tsdf.depth_weighting).
        self.depth_weighting = (
            tsdf.weight_sigma,
            tsdf.weight_sigma_quad,
            tsdf.weight_reference,
            tsdf.weight_floor,
        )
        # keyframe id -> pose it was fused with. Removing a keyframe from the volume needs
        # exactly that pose, so it is kept even after bundle adjustment moves the keyframe.
        self.pose_when_fused: dict[int, np.ndarray] = {}
        # Which voxel blocks each keyframe touched, and the reverse lookup. Filled when a
        # keyframe is fused, replaced when it is re-fused; for the future revisit search.
        self.blocks_by_keyframe: dict[int, np.ndarray] = {}  # keyframe id -> block codes
        self.keyframes_by_block: dict[int, list[int]] = {}  # block code -> keyframe ids
        # Counters for results.yaml: keyframes fused, re-fused after moving, time per fusion,
        # and what happened to each map alignment.
        self.stats = {"fused": 0, "refused": 0, "fuse_ms": [], "icp": dict.fromkeys(
            ["tried", "accepted", "low_overlap", "too_large"], 0
        )}  # fmt: skip
        # For accepted alignments only: how far ICP moved the keyframe, and how well it fit.
        self.icp_correction_cm: list[float] = []
        self.icp_rms_mm: list[float] = []
        self.icp_iterations: list[int] = []  # steps per alignment (M8 early stop), all tried

    # ------------------------------------------------------------------ fusion

    def _fuse(
        self, keyframe: Keyframe, camera_to_world: np.ndarray, remove: bool = False
    ) -> np.ndarray:
        """Fuse keyframe's RGB-D into the volume at a pose (or remove it); returns its blocks."""
        start_time = time.perf_counter()
        color = keyframe.color.astype(np.float32) / 255.0  # the volume stores colour in [0, 1]
        block_codes = self.volume.integrate(
            keyframe.depth, color, camera_to_world, self.intrinsics, remove=remove
        )
        self.stats["fuse_ms"].append((time.perf_counter() - start_time) * 1000)
        return block_codes

    def update(
        self, slam_map: Map, newest_keyframe_id: int, moved_by_ba: list[int] | None = None
    ) -> None:
        """After each keyframe: re-fuse settled keyframes that moved, fuse newly settled ones.

        moved_by_ba: the keyframes bundle adjustment just wrote new poses for. Only those can
        have moved, so only those are checked. None = check every fused keyframe (finish())."""
        config, timer = self.config, self.timer

        # 1. Keyframes already in the map that bundle adjustment has moved since (e.g. after
        # a revisit). Only checking here, no fusion, so the two steps are timed separately.
        # Small moves are ignored; re-fusing costs two integrations.
        with timer("keyframe.mapper.check_moved"):
            if moved_by_ba is None:
                candidates = list(self.pose_when_fused)
            else:
                # Ascending ids = the order keyframes were fused in (and the order the full
                # check used), so re-fusions happen in the same order: the voxel map's running
                # averages, and with them the results, stay exactly the same.
                candidates = sorted(set(moved_by_ba) & self.pose_when_fused.keys())
            moved = []
            for keyframe_id in candidates:
                pose_when_fused = self.pose_when_fused[keyframe_id]
                keyframe = slam_map.keyframes[keyframe_id]
                distance, angle = pose_change(pose_when_fused, keyframe.camera_to_world)
                if distance > config.refuse_translation or angle > config.refuse_rotation_deg:
                    moved.append(keyframe_id)

        # 2. Re-fuse them: take each out with the old pose, put it back with the new one
        # (in the same order as found).
        if moved:
            with timer("keyframe.mapper.refuse"):
                for keyframe_id in moved:
                    keyframe = slam_map.keyframes[keyframe_id]
                    self._fuse(keyframe, self.pose_when_fused[keyframe_id], remove=True)
                    block_codes = self._fuse(keyframe, keyframe.camera_to_world)
                    self.pose_when_fused[keyframe_id] = keyframe.camera_to_world.copy()
                    # At the new pose it touches different blocks: replace its records.
                    self._record_blocks(keyframe_id, block_codes)
                    self.stats["refused"] += 1

        # 3. Keyframes that have just settled: at least `settle_after` newer keyframes exist,
        # so they have left the bundle adjustment window. Ids are positions in the list, so
        # the settled ones are the first `settled_count`.
        with timer("keyframe.mapper.fuse"):
            settled_count = max(0, newest_keyframe_id - config.settle_after + 1)
            for keyframe in slam_map.keyframes[:settled_count]:
                if keyframe.id in self.pose_when_fused:  # already in the map
                    continue
                block_codes = self._fuse(keyframe, keyframe.camera_to_world)
                # Copy: bundle adjustment replaces keyframe.camera_to_world later, and step 1
                # compares against the pose used here.
                self.pose_when_fused[keyframe.id] = keyframe.camera_to_world.copy()
                self._record_blocks(keyframe.id, block_codes)
                self.stats["fused"] += 1

    def _record_blocks(self, keyframe_id: int, block_codes: np.ndarray) -> None:
        """Store the blocks a keyframe touched at the pose it is fused with, in both lookups.

        A re-fused keyframe first loses its old entries: block -> keyframes must not keep
        pointing to blocks it no longer touches."""
        for block_code in self.blocks_by_keyframe.get(keyframe_id, np.zeros(0, int)).tolist():
            keyframe_ids = self.keyframes_by_block.get(block_code)
            if keyframe_ids is not None and keyframe_id in keyframe_ids:
                keyframe_ids.remove(keyframe_id)
                if not keyframe_ids:  # no keyframe touches this block any more
                    del self.keyframes_by_block[block_code]
        self.blocks_by_keyframe[keyframe_id] = block_codes
        for block_code in block_codes.tolist():
            self.keyframes_by_block.setdefault(block_code, []).append(keyframe_id)

    def stale_block_records(self, slam_map: Map) -> int:
        """Check of the two lookups (for results.yaml): how many fused keyframes have records
        that differ from the blocks they touch at the pose they are fused with. 0 = correct.

        Recomputes the blocks the same way fusing does (volume.touched_blocks), without fusing.
        Both directions are checked: keyframe -> blocks, and block -> keyframes."""
        # block -> keyframes, turned back into keyframe -> blocks
        blocks_from_reverse: dict[int, set[int]] = {}
        for block_code, keyframe_ids in self.keyframes_by_block.items():
            for keyframe_id in keyframe_ids:
                blocks_from_reverse.setdefault(keyframe_id, set()).add(block_code)
        device = self.volume.device
        stale = 0
        for keyframe_id, pose in self.pose_when_fused.items():
            depth = torch.as_tensor(
                slam_map.keyframes[keyframe_id].depth, dtype=torch.float32, device=device
            )
            rotation, translation = world_to_camera(pose, device)
            expected = set(
                encode(self.volume.touched_blocks(depth, rotation, translation, self.intrinsics))
                .cpu()
                .numpy()
                .tolist()
            )
            stored = set(self.blocks_by_keyframe.get(keyframe_id, np.zeros(0, int)).tolist())
            if stored != expected or blocks_from_reverse.get(keyframe_id, set()) != expected:
                stale += 1
        return stale

    def finish(self, slam_map: Map) -> None:
        """End of the run: everything has settled."""
        # Pretend `settle_after` more keyframes came, so every keyframe counts as settled.
        self.update(slam_map, len(slam_map.keyframes) + self.config.settle_after)

    # ------------------------------------------------------------------ alignment

    def scan(self, keyframe: Keyframe) -> np.ndarray:
        """About `icp_points` depth points of the keyframe, evenly spread, camera frame."""
        depth = keyframe.depth
        # Pixels with a depth reading (0 = none) inside the range the volume fuses.
        has_usable_depth = (depth > 0) & (depth < self.volume.depth_max)
        pixel_indices = np.flatnonzero(has_usable_depth.ravel())
        # Keep every n-th of them, n chosen to leave at least `icp_points`: spread over the image.
        pixel_indices = pixel_indices[:: max(1, len(pixel_indices) // self.config.icp_points)]
        # Flat index -> (row, column), then pixel + depth -> 3D point in the camera frame.
        rows, columns = np.divmod(pixel_indices, depth.shape[1])
        return self.intrinsics.backproject(
            columns.astype(float), rows.astype(float), depth.ravel()[pixel_indices]
        )

    def align(self, keyframe: Keyframe) -> dict | None:
        """Align keyframe to the settled map. Accepted only if enough of it lands on mapped
        surface and the correction is small (drift-sized); then it becomes a link in bundle
        adjustment."""
        config = self.config
        if len(self.volume.codes) == 0:  # nothing fused yet (the first `settle_after` keyframes)
            return None
        icp_counts = self.stats["icp"]
        icp_counts["tried"] += 1
        # ICP of the keyframe's depth points against the fused surface, starting at its
        # current pose.
        alignment = align(
            self.volume, self.scan(keyframe), keyframe.camera_to_world,
            config.icp_iters, config.icp_huber, self.min_weight,
            self.depth_weighting if config.icp_depth_weighting else None,
            config.icp_stop, config.icp_stop_deg,
        )  # fmt: skip
        if alignment is not None:
            self.icp_iterations.append(alignment["iterations"])
        # Rejected when too little of the scan lands on mapped surface: the keyframe mostly
        # sees new parts of the scene, so the alignment would rest on a few points.
        # (align returns None when fewer than 50 points land on the surface.)
        if alignment is None or alignment["overlap"] < config.icp_min_overlap:
            icp_counts["low_overlap"] += 1
            return None
        # Rejected when ICP moved the keyframe further than drift could explain: more
        # likely a wrong alignment than a real correction.
        distance, angle = pose_change(keyframe.camera_to_world, alignment["camera_to_world"])
        if distance > config.icp_max_correction or angle > config.icp_max_correction_deg:
            icp_counts["too_large"] += 1
            return None
        icp_counts["accepted"] += 1
        self.icp_correction_cm.append(distance * 100)
        self.icp_rms_mm.append(alignment["rms"] * 1000)
        # Typical error of one alignment: local BA scales the information matrix with it.
        alignment["sigma"] = config.icp_link_sigma
        return alignment
