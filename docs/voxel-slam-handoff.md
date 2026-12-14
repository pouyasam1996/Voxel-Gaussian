# Hand-off from voxel-slam: Gaussians from the fine-to-coarse voxel map

voxel-slam (`../voxel-slam`) built an adaptive voxel map for Replica room0. This repo now trains
Gaussians from that map. The map comes over as two PLY files, not as code. This note says what
the files hold, how they were made, how to use them here, and what is still open.

## The maps

`data/maps/replica_room0_fine_to_coarse/` (git-ignored):

| file | voxel map | points | points at 1 / 2 / 4 cm |
|---|---|---|---|
| `surface_fine_to_coarse_2mm_6c.ply` | 100.2 MB | 685,567 | 546,741 / 91,481 / 47,345 |
| `surface_fine_to_coarse_4mm_12c.ply` | 79.5 MB | 505,594 | 362,800 / 81,956 / 60,838 |
| `results.yaml` | how they were made: git commit, rules, test views, stage times | | |

Each point has `x y z` (metres, Replica world frame), `nx ny nz`, `red green blue`, and
`voxel_size`, the voxel size of the map level the point came from (0.01, 0.02 or 0.04 m).
One point per zero crossing of the TSDF, so a voxel can hold several points.

**How they were made** (voxel-slam `scripts/benchmark_fine_to_coarse.py`, commit `0737f80`):

1. Fuse three uniform TSDF maps, 1, 2 and 4 cm, from every 12th Replica frame at the true poses.
2. Merge from fine to coarse. A 2 cm cell replaces its 1 cm voxels if the 2 cm map matches the
   1 cm map inside it: mean distance error and mean colour error at the 1 cm voxels next to the
   surface within the tolerances. The file names give them: `2mm_6c` means 2 mm and 6/255,
   `4mm_12c` means 4 mm and 12/255. A 4 cm cell merges only if all its 2 cm cells merged and
   the 4 cm map also matches the 1 cm map.
3. Keep the 4 cm map everywhere, and finer voxels only where cells did not merge, plus their
   +x/+y/+z neighbour cells so that sampling inside a kept cell finds all 8 corners.

**How they compare in voxel-slam** (Replica room0, frames 6 / 706 / 1406 held out, the TSDF ray
cast, no Gaussians):

| map | memory MB | PSNR | completion cm | build s |
|---|---|---|---|---|
| uniform 1 cm | 437.9 | 27.01 | 0.46 | 9.1 |
| coarse-to-fine (the first adaptive map) | 34.9 | 24.44 | 1.49 | 16.6 |
| fine-to-coarse 2 mm / 6 | 100.2 | 27.41 | 1.03 | 16.9 (fuse 1 cm 9.1, 2 cm 5.1, 4 cm 2.1, simplify 0.5) |
| fine-to-coarse 4 mm / 12 | 79.5 | 27.13 | 1.16 | about the same |

These PSNR values are not comparable with this repo's Gaussian PSNR: other images (full
resolution, stride 2) and other held-out frames.

## Using them here

```
uv run python scripts/run_gaussians.py --set \
    train.surface_ply=maps/replica_room0_fine_to_coarse/surface_fine_to_coarse_2mm_6c.ply
```

`train.surface_ply` replaces `train.slam_run`. The path is absolute or relative to
`<VG_DATA_ROOT>/`.

- **Cameras:** the dataset's true poses, because the map was fused at them. The keyframes are
  every `train.ply_keyframe_step`-th frame (default 12). The held-out frames lie halfway between
  keyframes, as in SLAM runs.
- **Blobs:** one level per `voxel_size`, each through `gaussians/init.py` `from_surface`.
- **Not available:** a PLY holds no voxel volume, so `surface.mode` must be `free` and
  `adaptive.enabled` false. Camera re-alignment is skipped.
- **Surface score:** compares the PLY's points (`ply`) and the blobs (`blobs`) with the
  reference, without a detailed / flat split.
- **Anchor radius:** `refine.anchor_radius` counts in voxels of the coarsest level (4 cm), as
  adaptive runs count it in the coarse map's voxels.

**Frame check.** Projected into frames 0, 6, 706, 1406 and 1992 with this repo's loader, the
PLY's depth differs from the sensor depth by 6–7 mm (median). The same points moved to
"frame 0 = origin" coordinates give 1.1 m. Both repos read Replica's `traj.txt` unchanged.

## First result (2026-12-13, 2 mm / 6, 200 steps, MPS)

Run `outputs/replica_room0/2026-12-13_142151_base`:

| | value |
|---|---|
| blobs | 579,051 (41,967 at 4 cm, 81,242 at 2 cm, 455,842 at 1 cm) |
| held-out PSNR | 20.94 dB before training, 25.44 dB after 200 steps (SSIM 0.797) |
| held-out depth error | 1.57 cm, coverage 100 % |
| surface accuracy, PLY points | 2.34 mm (median 1.88 mm, 97 % within 5 mm), completeness 9.62 mm |
| surface accuracy, blobs after training | 9.60 mm (median 8.88 mm), completeness 14.94 mm |
| time | setup 0.4 s, training 416 s (2.1 s a step), scoring 206 s |

## Open points

- **Training time.** It grows with the number of blobs. Earlier runs here: 162k blobs 0.9 s a
  step, 1.49 M blobs 17.7 s. The plan is to train less: start from the voxel map's colour and
  geometry, then optimise only the blobs whose error stays high.
- **Blobs drift off the surface.** Blob accuracy went from 2.34 mm (the PLY) to 9.60 mm in 200
  steps. The anchor radius allows 4 cm for every blob, which may be too loose for 1 cm blobs;
  untested.
- **Zero normals.** 0.14 % of the points (988 in 2 mm / 6, 534 in 4 mm / 12) have a zero
  normal: at the edge of a kept fine block, the normal lacks a neighbour voxel. A voxel whose
  points all have zero normals gives a blob with an unturned z axis.
- **Completion.** The merged 4 cm cells give only a few surface points: map completion is
  1.03 cm against 0.46 cm for uniform 1 cm, while the points are accurate.
- **Other datasets.** Only Replica room0 exists so far. TUM fr1_desk would need a map made
  with voxel-slam first.

Later results (better starting settings, training resolution, flat-top kernel, a 1000-step run
at 28.09 dB on voxel-slam's views): [fast-gaussians-findings.md](fast-gaussians-findings.md).
