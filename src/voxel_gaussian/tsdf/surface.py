"""Surface points from a TSDF grid, and a small PLY writer (ported from gaussian-slam step 4).

The surface lies where the stored distance changes sign between two neighbouring voxels.
Along each axis, voxel o (value a) and its neighbour i (value b) with a * b < 0 give one
point, placed where the straight line between a and b reaches 0:
  point = o + r * axis,   r = a / (a - b)   (0 at o, 1 at i)
Colour and normal are blended with the same r.

The normal is the direction in which the distance grows fastest (towards free space),
from central differences: n_x = value(x + 1) - value(x - 1), and the same for y and z.

Same rules as Open3D's extract_point_cloud: only voxels seen by more than `min_weight`
frames take part.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from voxel_gaussian.tsdf.volume import TSDFVolume, encode, find


def extract_points(vol: TSDFVolume, min_weight: float = 3.0):
    """(P, 3) points, (P, 3) colours in [0, 1], (P, 3) unit normals."""
    ijk, tsdf, _, color = vol.voxels(min_weight)
    codes = encode(ijk)
    order = torch.argsort(codes)
    codes, ijk, tsdf, color = codes[order], ijk[order], tsdf[order], color[order]
    axes = torch.eye(3, dtype=torch.long, device=ijk.device)

    def neighbour(offset):
        return find(codes, encode(ijk + offset))

    grad = torch.zeros(len(ijk), 3, device=ijk.device)
    for a in range(3):
        ip, fp = neighbour(axes[a])
        im, fm = neighbour(-axes[a])
        grad[:, a] = torch.where(fp & fm, tsdf[ip] - tsdf[im], torch.zeros_like(tsdf))

    points, colors, normals = [], [], []
    for a in range(3):
        i, found = neighbour(axes[a])
        cross = found & (tsdf * tsdf[i] < 0)
        o, i = cross.nonzero().squeeze(1), i[cross]
        r = (tsdf[o] / (tsdf[o] - tsdf[i]))[:, None]
        points.append((ijk[o].float() + r * axes[a].float()) * vol.voxel_size)
        colors.append((1 - r) * color[o] + r * color[i])
        normals.append((1 - r) * grad[o] + r * grad[i])
    return torch.cat(points), torch.cat(colors), F.normalize(torch.cat(normals), dim=-1)


def save_ply(path, points, colors=None, normals=None):
    """Write points (and colours in [0, 1], normals) as a binary PLY file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = ["property float x", "property float y", "property float z"]
    if normals is not None:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
        header += ["property float nx", "property float ny", "property float nz"]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
        header += ["property uchar red", "property uchar green", "property uchar blue"]

    data = np.empty(len(points), dtype=fields)
    p = points.cpu().numpy()
    data["x"], data["y"], data["z"] = p[:, 0], p[:, 1], p[:, 2]
    if normals is not None:
        n = normals.cpu().numpy()
        data["nx"], data["ny"], data["nz"] = n[:, 0], n[:, 1], n[:, 2]
    if colors is not None:
        c = (colors.clamp(0, 1) * 255).round().byte().cpu().numpy()
        data["red"], data["green"], data["blue"] = c[:, 0], c[:, 1], c[:, 2]

    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    lines += [*header, "end_header"]
    with path.open("wb") as f:
        f.write(("\n".join(lines) + "\n").encode("ascii"))
        f.write(data.tobytes())


PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}


def load_ply(path):
    """Read a binary little-endian point PLY: surface points saved by save_ply, or by
    voxel-slam's scripts/benchmark_fine_to_coarse.py (one extra property per point,
    voxel_size: the voxel size in metres of the map level each point came from).

    Returns (points (P, 3), colours (P, 3) in [0, 1], normals (P, 3), voxel sizes (P,) or
    None), float32 tensors on the CPU. Normals are as saved; a point whose normal could not be
    computed has (0, 0, 0)."""
    with Path(path).open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        count, fields, in_vertex = 0, [], False
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            words = line.split()
            if words[:1] == ["format"] and words[1] != "binary_little_endian":
                raise ValueError(f"{path}: only binary_little_endian PLY is read, got {words[1]}")
            if words[:2] == ["element", "vertex"]:
                count, in_vertex = int(words[2]), True
            elif words[:1] == ["element"]:
                in_vertex = False
            elif words[:1] == ["property"] and in_vertex:
                fields.append((words[2], PLY_TYPES[words[1]]))
        dtype = np.dtype(fields)
        vertices = np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)

    def columns(*names):
        return torch.from_numpy(np.stack([vertices[n].astype(np.float32) for n in names], -1))

    points = columns("x", "y", "z")
    colors = columns("red", "green", "blue") / 255.0
    normals = columns("nx", "ny", "nz")
    sizes = None
    if "voxel_size" in vertices.dtype.names:
        sizes = torch.from_numpy(vertices["voxel_size"].astype(np.float32))
    return points, colors, normals, sizes
