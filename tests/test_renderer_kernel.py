"""The renderer's blob kernel exp(-q^(p/2) / 2): Gaussian (p = 2) and flat top (p = 4).

The tiled renderer only blends a blob into the tiles within its reach. A brute-force reference
blends every blob into every pixel, nearest first; the two agree up to what lies beyond the
reach (alpha < 1/255 there), so a reach that is too small for a kernel shows up as a mismatch.
"""

import math

import pytest
import torch

from voxel_gaussian.gaussians.camera import Camera
from voxel_gaussian.gaussians.renderer import (
    MAX_ALPHA,
    MIN_ALPHA,
    blob_reach,
    project_blobs,
    render_tiled,
)


def scene(n=40, seed=0):
    """n flat blobs 2-4 m in front of a 64 x 48 camera at the origin, looking along +z."""
    g = torch.Generator().manual_seed(seed)
    means = torch.stack(
        [
            (torch.rand(n, generator=g) - 0.5) * 2.0,
            (torch.rand(n, generator=g) - 0.5) * 1.5,
            2 + 2 * torch.rand(n, generator=g),
        ],
        dim=-1,
    )
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scales = torch.stack(
        [0.02 + 0.06 * torch.rand(n, generator=g), 0.02 + 0.06 * torch.rand(n, generator=g),
         torch.full((n,), 0.005)], dim=-1,
    )  # fmt: skip
    colors = torch.rand(n, 3, generator=g)
    opacities = 0.5 + 0.49 * torch.rand(n, generator=g)
    cam = Camera(torch.eye(3), torch.zeros(3), 40.0, 40.0, 32.0, 24.0, 64, 48)
    return means, quats, scales, colors, opacities, cam


def brute_force(means, quats, scales, colors, opacities, cam, kernel_power):
    """Every blob at every pixel, nearest first (no tiles, no reach, no early stop)."""
    ids, mean2d, z, _, (A, B, C) = project_blobs(means, quats, scales, cam)
    v, u = torch.meshgrid(torch.arange(cam.height) + 0.5, torch.arange(cam.width) + 0.5,
                          indexing="ij")  # fmt: skip
    image = torch.zeros(cam.height, cam.width, 3)
    light = torch.ones(cam.height, cam.width)
    for k in torch.argsort(z).tolist():
        dx, dy = u - mean2d[k, 0], v - mean2d[k, 1]
        q = A[k] * dx**2 + 2 * B[k] * dx * dy + C[k] * dy**2
        alpha = (opacities[ids[k]] * torch.exp(-0.5 * q ** (kernel_power / 2))).clamp(max=MAX_ALPHA)
        image += (light * alpha)[..., None] * colors[ids[k]]
        light = light * (1 - alpha)
    return image


@pytest.mark.parametrize("kernel_power", [2.0, 4.0])
def test_tiled_matches_brute_force(kernel_power):
    means, quats, scales, colors, opacities, cam = scene()
    tiled = render_tiled(means, quats, scales, colors, opacities, cam, light_eps=0.0,
                         kernel_power=kernel_power)[0]  # fmt: skip
    reference = brute_force(means, quats, scales, colors, opacities, cam, kernel_power)
    # only what lies beyond a blob's reach is missing: < 1/255 per blob there
    assert (tiled - reference).abs().max().item() < 4 * MIN_ALPHA


@pytest.mark.parametrize("kernel_power", [2.0, 4.0, 6.0])
def test_reach_is_where_alpha_reaches_the_cutoff(kernel_power):
    opacities = torch.tensor([0.05, 0.5, 0.99])
    k2 = blob_reach(opacities, kernel_power)
    alpha = opacities * torch.exp(-0.5 * k2 ** (kernel_power / 2))
    assert torch.allclose(alpha, torch.full_like(alpha, MIN_ALPHA), rtol=1e-5)


def test_reach_shrinks_for_flat_top():
    k2 = blob_reach(torch.tensor([0.99]), 2.0), blob_reach(torch.tensor([0.99]), 4.0)
    assert math.sqrt(k2[0].item()) == pytest.approx(3.33, abs=0.01)
    assert math.sqrt(k2[1].item()) == pytest.approx(1.82, abs=0.01)
    assert blob_reach(torch.tensor([MIN_ALPHA / 2]), 4.0).item() < 0  # invisible stays invisible


def test_flat_top_meets_fewer_tiles():
    means, quats, scales, colors, opacities, cam = scene()
    pairs = [render_tiled(means, quats, scales, colors, opacities, cam, kernel_power=p)[3]["pairs"]
             for p in (2.0, 4.0)]  # fmt: skip
    assert pairs[1] < pairs[0]


def test_kernel_power_below_two_is_refused():
    means, quats, scales, colors, opacities, cam = scene(n=3)
    with pytest.raises(ValueError, match="kernel_power"):
        render_tiled(means, quats, scales, colors, opacities, cam, kernel_power=1.5)
