"""Sparse TSDF voxel grid (truncated signed distance), ported from gaussian-slam step 4.

The idea: cut space into small cubes (voxels). Each voxel stores how far it is from the
nearest surface, measured along the camera's viewing axis z:
  positive = in front of the surface (free space), negative = behind it (inside)
Distances are clipped to +-trunc and divided by trunc, so every value is in [-1, 1].
Each new depth image updates a running average, so the noise of single frames cancels out.
The surface is where the value crosses zero (see surface.py).

Only space near surfaces is stored: voxels come in blocks of B x B x B, and a block is
created the first time a depth measurement lands near it. Blocks are found by a sorted
list of integer codes (one code per block) and binary search.

The update rules copy Open3D's VoxelBlockGrid CPU kernel, so both give the same surface:
  - voxel (i, j, k) sits at world position (i, j, k) * voxel_size
  - depth is read at one pixel, no blending of neighbours
  - sdf = measured depth - voxel depth along z;  skipped if sdf < -trunc
  - value = (weight * value + new) / (weight + 1);  weight += 1, no cap

Changes from gaussian-slam: poses are camera -> world (T_wc, 4x4) with Intrinsics, as in the
SLAM code; integrate() can also REMOVE a frame (exact inverse of adding it, given the same
images and pose), so a keyframe whose pose was corrected can be moved; and it returns the
codes of the blocks the frame touched (what the camera saw).

Depth weighting (M8, optional: depth_weighting=(sigma, sigma_quad, reference, floor)).
Depth gets noisier with distance; with the sensor model sigma_z(d) = sigma + sigma_quad * d^2
a far measurement should count less than a near one. Each measurement then adds
    m = ((sigma_z(reference) / sigma_z(d))^2, limited to [floor, 1])
instead of 1: value = (W * value + m * new) / (W + m), W += m. A measurement at or nearer
than `reference` metres counts as one full frame, so `weight` stays "frames' worth of
measurement" and min_weight keeps its meaning for near views; voxels seen only from far
away need more views to count as surface. Removal is the same inverse with m.
Off (None): every measurement adds exactly 1, the original arithmetic.
"""

import math

import numpy as np
import torch

from voxel_gaussian.common.camera import Intrinsics

EMPTY = 1e-3  # depth weighting: a voxel whose weight falls below this after removal is empty
_OFF = 1 << 20  # shift coordinates to be positive; 21 bits each fit into one int64


def encode(ijk: torch.Tensor) -> torch.Tensor:
    """(N, 3) integer coordinates -> (N,) int64 codes, one per coordinate."""
    x = ijk + _OFF
    return (x[:, 0] << 42) | (x[:, 1] << 21) | x[:, 2]


def find(sorted_codes: torch.Tensor, query: torch.Tensor):
    """Positions of `query` codes in `sorted_codes`, and whether each one was found."""
    if len(sorted_codes) == 0:
        zeros = torch.zeros_like(query)
        return zeros, zeros.bool()
    idx = torch.searchsorted(sorted_codes, query).clamp(max=len(sorted_codes) - 1)
    return idx, sorted_codes[idx] == query


def depth_weights(depth: torch.Tensor, depth_weighting) -> torch.Tensor:
    """Weight m of each depth measurement (see the module docstring); depth in metres."""
    sigma, sigma_quad, reference, floor = depth_weighting
    noise = sigma + sigma_quad * depth**2
    reference_noise = sigma + sigma_quad * reference**2
    return ((reference_noise / noise) ** 2).clamp(min=floor, max=1.0)


def world_to_camera(T_wc: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    """R, t with x_cam = R x_world + t, as float32 tensors."""
    R = T_wc[:3, :3].T
    t = -R @ T_wc[:3, 3]
    return (
        torch.as_tensor(R, dtype=torch.float32, device=device),
        torch.as_tensor(t, dtype=torch.float32, device=device),
    )


class TSDFVolume:
    def __init__(
        self,
        voxel_size: float = 0.02,
        block: int = 8,
        trunc_voxels: float = 4.0,
        depth_max: float = 10.0,
        device="cpu",
        depth_weighting: tuple[float, float, float, float] | None = None,
    ):
        self.voxel_size = voxel_size
        # (sigma, sigma_quad, reference depth, floor) or None: see the module docstring
        self.depth_weighting = tuple(depth_weighting) if depth_weighting is not None else None
        self.block = block
        self.trunc = trunc_voxels * voxel_size  # in metres
        self.depth_max = depth_max
        self.device = torch.device(device)
        b3 = block**3
        r = torch.arange(block, device=self.device)
        # (B^3, 3) offsets of the voxels inside one block; voxel (x, y, z) is row x*B*B + y*B + z
        self.local = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        # One row per block, rows kept sorted by code.
        self.codes = torch.empty(0, dtype=torch.long, device=self.device)
        self.keys = torch.empty(0, 3, dtype=torch.long, device=self.device)  # block coordinates
        self.tsdf = torch.empty(0, b3, device=self.device)
        self.weight = torch.empty(0, b3, device=self.device)
        self.color = torch.empty(0, b3, 3, device=self.device)

    def touched_blocks(self, depth, R, t, K: Intrinsics, down: int = 4) -> torch.Tensor:
        """(M, 3) blocks within +-trunc of the measured surface, from every `down`-th pixel.

        Each pixel is lifted to 3D at a few depths between depth - trunc and depth + trunc
        (every half block), and the blocks containing those points are kept.
        """
        d = depth[::down, ::down]
        rows = torch.arange(d.shape[0], device=self.device) * down
        cols = torch.arange(d.shape[1], device=self.device) * down
        v, u = torch.meshgrid(rows.float(), cols.float(), indexing="ij")
        ok = (d > 0) & (d <= self.depth_max)
        d, u, v = d[ok], u[ok], v[ok]

        steps = math.ceil(2 * self.trunc / (self.voxel_size * self.block / 2)) + 1
        s = torch.linspace(-1, 1, steps, device=self.device)
        z = (d[:, None] + s * self.trunc).reshape(-1)
        u = u[:, None].expand(-1, steps).reshape(-1)
        v = v[:, None].expand(-1, steps).reshape(-1)
        keep = z > 0
        z, u, v = z[keep], u[keep], v[keep]

        # Pixel -> camera frame -> world frame: x_world = R^T (x_cam - t), written for rows.
        p_cam = torch.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], -1)
        p_world = (p_cam - t) @ R
        keys = torch.floor(p_world / (self.voxel_size * self.block)).long()
        return torch.unique(keys, dim=0)

    def _allocate(self, keys: torch.Tensor) -> torch.Tensor:
        """Create the blocks that don't exist yet; return the row of every key."""
        codes = encode(keys)
        _, found = find(self.codes, codes)
        new = ~found
        if new.any():
            n, b3 = int(new.sum()), self.block**3
            self.codes = torch.cat([self.codes, codes[new]])
            self.keys = torch.cat([self.keys, keys[new]])
            self.tsdf = torch.cat([self.tsdf, self.tsdf.new_zeros(n, b3)])
            self.weight = torch.cat([self.weight, self.weight.new_zeros(n, b3)])
            self.color = torch.cat([self.color, self.color.new_zeros(n, b3, 3)])
            order = torch.argsort(self.codes)
            self.codes, self.keys = self.codes[order], self.keys[order]
            self.tsdf, self.weight, self.color = (
                self.tsdf[order],
                self.weight[order],
                self.color[order],
            )
        idx, _ = find(self.codes, codes)
        return idx

    @torch.no_grad()
    def integrate(
        self, depth, color, T_wc: np.ndarray, K: Intrinsics, remove: bool = False,
        only_blocks: torch.Tensor | None = None,
    ) -> np.ndarray:  # fmt: skip
        """Fuse one frame (or remove it again): depth (H, W) in metres, colour (H, W, 3) in
        [0, 1], camera -> world pose T_wc. Returns the codes of the blocks it touched.

        Removing undoes the running average exactly: value = (w * value - new) / (w - 1),
        weight -= 1 (a voxel back at weight 0 is empty again); with depth weighting, the
        same with the measurement's weight m in place of 1. It needs the same images and
        the same pose that were used to add the frame.
        only_blocks: sorted block codes; blocks outside them are never created or updated
        (the fine level of tsdf/adaptive.py).
        """
        depth = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
        color = torch.as_tensor(color, dtype=torch.float32, device=self.device)
        R, t = world_to_camera(T_wc, self.device)
        keys = self.touched_blocks(depth, R, t, K)
        if only_blocks is not None:
            keys = keys[find(only_blocks, encode(keys))[1]]
        idx = self._allocate(keys)
        b3 = self.block**3

        # Every voxel of the touched blocks: integer coordinates and its row in the storage.
        ijk = (self.keys[idx][:, None, :] * self.block + self.local).reshape(-1, 3)
        flat = (idx[:, None] * b3 + torch.arange(b3, device=self.device)).reshape(-1)

        # Voxel -> camera frame -> pixel.
        p_cam = (ijk.float() * self.voxel_size) @ R.T + t
        x, y, z = p_cam.unbind(-1)
        zs = z.clamp(min=1e-6)  # avoids dividing by 0; those voxels are dropped below
        u = K.fx * x / zs + K.cx
        v = K.fy * y / zs + K.cy
        H, W = depth.shape
        ok = (z > 0) & (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
        flat, z, ui, vi = flat[ok], z[ok], u[ok].long(), v[ok].long()  # .long() rounds down here

        # Signed distance along z, kept only near and in front of the surface.
        d = depth[vi, ui]
        sdf = d - z
        ok = (d > 0) & (d <= self.depth_max) & (sdf >= -self.trunc)
        flat, sdf, ui, vi = flat[ok], sdf[ok], ui[ok], vi[ok]
        sdf = sdf.clamp(max=self.trunc) / self.trunc

        # Running averages; views share memory with the storage, so this updates it.
        tsdf, weight, rgb = self.tsdf.view(-1), self.weight.view(-1), self.color.view(-1, 3)
        w = weight[flat]
        if self.depth_weighting is not None:
            self._weighted_update(flat, w, sdf, color[vi, ui], depth[vi, ui], remove)
        elif not remove:
            tsdf[flat] = (w * tsdf[flat] + sdf) / (w + 1)
            rgb[flat] = (w[:, None] * rgb[flat] + color[vi, ui]) / (w[:, None] + 1)
            weight[flat] = w + 1
        else:
            w1 = (w - 1).clamp(min=0)
            left = (w1 > 0)[:, None]
            tsdf[flat] = torch.where(left[:, 0], (w * tsdf[flat] - sdf) / w1.clamp(min=1), 0.0)
            rgb[flat] = torch.where(
                left, (w[:, None] * rgb[flat] - color[vi, ui]) / w1.clamp(min=1)[:, None], 0.0
            )
            weight[flat] = w1
        return encode(keys).cpu().numpy()

    def _weighted_update(self, flat, w, sdf, rgb_new, measured_depth, remove: bool) -> None:
        """Running averages with per-measurement weights m (depth weighting)."""
        tsdf, weight, rgb = self.tsdf.view(-1), self.weight.view(-1), self.color.view(-1, 3)
        m = depth_weights(measured_depth, self.depth_weighting)
        if not remove:
            w_new = w + m
            tsdf[flat] = (w * tsdf[flat] + m * sdf) / w_new
            rgb[flat] = (w[:, None] * rgb[flat] + m[:, None] * rgb_new) / w_new[:, None]
            weight[flat] = w_new
            return
        # Removal. Float rounding leaves tiny remainders where the voxel should be empty:
        # below EMPTY (far under the smallest weight a frame can add, `floor`) it is emptied.
        w_left = w - m
        left = w_left > EMPTY
        safe = torch.where(left, w_left, torch.ones_like(w_left))
        tsdf[flat] = torch.where(left, (w * tsdf[flat] - m * sdf) / safe, 0.0)
        rgb[flat] = torch.where(
            left[:, None], (w[:, None] * rgb[flat] - m[:, None] * rgb_new) / safe[:, None], 0.0
        )
        weight[flat] = torch.where(left, w_left, 0.0)

    def voxels(self, min_weight: float = 0.0):
        """Voxels seen by more than `min_weight` frames: (N, 3) coordinates, tsdf, weight, colour."""
        ijk = (self.keys[:, None, :] * self.block + self.local).reshape(-1, 3)
        keep = self.weight.view(-1) > min_weight
        return (
            ijk[keep],
            self.tsdf.view(-1)[keep],
            self.weight.view(-1)[keep],
            self.color.view(-1, 3)[keep],
        )

    def state(self) -> dict:
        """Everything needed to rebuild the grid later (run_slam.py saves it, run_gaussians.py
        reads it). Plain tensors and numbers, so torch.load(weights_only=True) accepts it."""
        return {
            "voxel_size": self.voxel_size,
            "block": self.block,
            "trunc_voxels": self.trunc / self.voxel_size,
            "depth_max": self.depth_max,
            # None when off; a plain list otherwise (torch.load(weights_only=True) accepts it)
            "depth_weighting": list(self.depth_weighting) if self.depth_weighting else None,
            **{k: getattr(self, k).cpu() for k in ("codes", "keys", "tsdf", "weight", "color")},
        }

    @classmethod
    def from_config(cls, tsdf, device="cpu") -> "TSDFVolume":
        """Volume with the tsdf section's settings (common/config.py TSDFConfig)."""
        weighting = None
        if tsdf.depth_weighting:
            weighting = (
                tsdf.weight_sigma,
                tsdf.weight_sigma_quad,
                tsdf.weight_reference,
                tsdf.weight_floor,
            )
        return cls(tsdf.voxel, tsdf.block, tsdf.trunc_voxels, tsdf.depth_max, device, weighting)

    @classmethod
    def from_state(cls, state: dict, device="cpu") -> "TSDFVolume":
        vol = cls(
            state["voxel_size"], state["block"], state["trunc_voxels"], state["depth_max"], device,
            state.get("depth_weighting"),  # absent in volumes saved before M8
        )  # fmt: skip
        for k in ("codes", "keys", "tsdf", "weight", "color"):
            setattr(vol, k, state[k].to(vol.device))
        return vol

    def memory_mb(self) -> float:
        """Storage used by tsdf + weight + colour (5 floats per voxel)."""
        return len(self.codes) * self.block**3 * 5 * 4 / 1e6
