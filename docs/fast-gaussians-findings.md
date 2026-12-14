# Fast Gaussians from the fine-to-coarse voxel map: findings (2026-12-13)

Goal: train 3D Gaussians from voxel-slam's fine-to-coarse voxel map (see
[voxel-slam-handoff.md](voxel-slam-handoff.md)) as fast as possible, starting from what the map
already knows instead of training everything.

Everything below is Replica room0, true poses, the `2mm_6c` map (579,051 blobs, one per surface
cell), Apple M3 (16 GB, MPS), unless a row says otherwise. Numbers are measured; explanations
marked *inferred* are not.

## Scoring setups

Numbers from different setups are not comparable.

| name | frames | resolution | used for |
|---|---|---|---|
| 3 views | voxel-slam's test frames 6, 706, 1406 | 600x340 | the only setup comparable to voxel-slam's ray-cast PSNR (27.41 dB) |
| 10 views | 10 frames halfway between keyframes | 600x340 | short training curves |
| run_gaussians | 100 frames halfway between keyframes | the training resolution | full runs |

PSNR as voxel-slam computes it: mean squared colour error over pixels with sensor depth.

## 1. Starting settings (no training, 3 views)

`width` is the blob's standard deviation across the surface, in voxels.

| width | opacity | PSNR | light leaking through |
|---|---|---|---|
| 0.5 | 0.9 (old default) | 19.28 dB | 8.3 % |
| 0.6 | 0.99 | 23.27 dB | 2.6 % |
| **0.7** | **0.99** | **24.11 dB** | 1.0 % |
| 0.8 | 0.99 | 23.93 dB | 0.35 % |
| 1.0 | 0.9 | 23.09 dB | 0.1 % (colours blur, depth error 5.6 cm) |

The old default leaves visible seams along the 4 cm grid. A cell's crossing points sit on the
edges that start at its corner, so blobs form a grid with 1-voxel spacing; at sigma = 0.5 voxel and
opacity 0.9 a cell centre gets alpha = 1 - (1 - 0.9 e^-1)^4 = 0.80. Thickness (0.05 or 0.1 voxel)
makes no difference.

## 2. Cost of a training step

| | 300x170 (stride 4) | 600x340 (stride 2) |
|---|---|---|
| forward | 0.61 s | 0.57 s |
| backward | 1.04 s | 1.25 s |
| projection, pairing, Adam | < 0.05 s | < 0.05 s |
| blobs per pixel | 6.9 | 1.7 |
| blobs per 16x16 tile | 1402 | 448 |

Cost follows (blob, tile) pairs, not pixels: higher resolution is almost free. Full resolution
(1200x680) costs 3.2 s a step. Training colours only halves the step (0.92 s).

## 3. Short training runs (150 steps, 10 views, all parameters unless noted)

| run | start | resolution | s/step | 0 | 50 | 100 | 150 steps |
|---|---|---|---|---|---|---|---|
| A | width 0.5, opacity 0.9 | 300x170 | 1.70 | 19.59 | 21.55 | 22.24 | 22.46 |
| B | width 0.7, opacity 0.99 | 300x170 | 1.76 | 23.19 | 24.51 | 24.82 | 24.64 |
| C | width 0.7, opacity 0.99 | 600x340 | 1.98 | 23.19 | 24.92 | 25.87 | 26.46 |
| D | as C, colours only | 600x340 | 0.91 | 23.19 | 23.38 | 23.51 | 23.63 |
| E | width 1.0, opacity 0.99 | 600x340 | 2.27 | 22.11 | 23.56 | 24.55 | 25.25 |
| F | as C, colours solved first | 600x340 | 1.99 | 25.10 | 25.67 | 26.08 | 26.55 |
| **G** | **flat-top kernel, width 0.9** | 600x340 | (shared GPU) | 23.97 | 25.80 | 26.71 | **27.32** |

- The new start is worth more than 150 steps from the old one (A ends below C's step 0).
- At 300x170 several 1 cm blobs share a pixel; training peaks and then gets worse (B). At 600x340
  it keeps improving (C).
- Colour-only Adam is slow (learning rate 0.0025 in logit space). Solving colours directly with
  the geometry fixed (SIRT: rendered colour is linear in blob colours, sums from one backward
  pass with colour channels [c, 1]) gives +1.4 dB in 38 s and plateaus at 25.15 dB; as a head
  start for Adam (F) it is worth only +0.09 dB by step 150.
- The flat-top kernel (G) stays ~0.85 dB ahead of the Gaussian at every checkpoint. G shared
  the GPU with another run, so its step time (5.3 s) is not valid.

## 4. Full run: 1000 steps at full resolution

`outputs/replica_room0/2026-12-13_154420_base`:

```
uv run python scripts/run_gaussians.py --set \
  train.surface_ply=maps/replica_room0_fine_to_coarse/surface_fine_to_coarse_2mm_6c.ply \
  gaussians.width=0.7 gaussians.opacity=0.99 train.stride=1 refine.steps=1000 \
  refine.log_every=100 render.depth=plane
```

| | value |
|---|---|
| held-out PSNR (100 frames, 1200x680) | 24.86 dB before, **32.80 dB** after (SSIM 0.929) |
| 3 views at 600x340 | **28.09 dB** (voxel-slam ray-cast of the same map: 27.41 dB) |
| 3 views at 1200x680 | 33.50 dB |
| depth error | 0.26 cm |
| blob surface accuracy | 4.31 mm (the 200-step stride-4 run drifted to 9.60 mm) |
| time | setup 0.4 s, training 3504 s (about 14 min of it shared the GPU), scoring 318 s |
| peak memory | 14.7 GB of 16 GB |

The last held-out frame scores 21.9 dB: a ceiling strip the map has no surface for.

## 5. Why the start is below voxel-slam's 27.4 dB

27.41 dB is voxel-slam's ray-caster drawing the voxel volume, not a Gaussian model. On the 3
views:

| | PSNR |
|---|---|
| ray-cast of the volume | 27.41 dB |
| Gaussians, best start | 24.11 dB |
| Gaussians, old default start | 19.28 dB |

- Depth edges: pixels near a depth discontinuity are 6.3 % of the image and carry 31 % of the
  error (17.2 dB there against 25.3 dB elsewhere), about 1.6 dB of the gap. The ray-caster gives
  each pixel one surface; a Gaussian's tail smears the foreground over the background.
- Flat areas, about 1.7 dB (*inferred* causes): a Gaussian on a grid either leaves gaps or blurs;
  the PLY keeps one averaged colour per cell instead of the volume's continuous colour; the map
  was merged under the ray-caster's trilinear blending, not under Gaussian blending.

Training passes the ray-cast: 28.09 dB on the same views after 1000 steps (section 4).

## 6. Flat-top kernel

`render.kernel_power` p sets the blob kernel exp(-q^(p/2) / 2), q = squared distance from the
centre in spreads: 2 = Gaussian (default, output bit-identical to before), 4 = flat top. A
flat-top blob is nearly opaque out to about one spread and then drops fast, so it covers its
cell with less spill into its neighbours. Its reach (alpha above 1/255) is 1.82 spreads at
opacity 0.99 instead of 3.33, so it meets fewer tiles. Use it with a wider blob
(`gaussians.width=0.9`).

| kernel (no training, 3 views) | PSNR | near edges | elsewhere |
|---|---|---|---|
| Gaussian, width 0.7 | 24.11 dB | 17.15 dB | 25.34 dB |
| flat top p = 4, width 0.9 | 25.01 dB | 18.30 dB | 26.08 dB |
| flat top p = 4, width 0.5 | 15.54 dB | - | - (11 % of the light leaks) |

Under training see run G (section 3). Not yet measured with the in-repo renderer: its own
step time, and a 1000-step or full-resolution run.

## 7. Does the fine-to-coarse map help?

The maps themselves (voxel-slam's ray-caster, same keyframes and views):

| map | cells | memory | PSNR | F-score at 1 cm |
|---|---|---|---|---|
| uniform 2 cm | 350k | 115 MB | 24.71 | 0.84 |
| uniform 1 cm | 1,387k | 438 MB | 27.01 | 0.99 |
| fine-to-coarse 2mm_6c | 579k | 100 MB | 27.41 | 0.72 |

Gaussians on them (earlier runs, other poses, so only indicative): uniform 1 cm (1.49 M blobs,
SLAM poses) took 17.7 s a step and reached 25.99 dB in 1000 steps (4.9 h); the fine-to-coarse
map took 2.08 s a step and reached 25.44 dB in 200 steps (6.9 min). Same image quality with
about 2.5x fewer blobs, much faster steps, less geometric precision in merged areas. An
equal-recipe comparison against uniform maps has not been run.

## Recommended settings

`gaussians.width=0.7 gaussians.opacity=0.99 render.depth=plane`, training at 600x340 or full
resolution (not 300x170). With `render.kernel_power=4`, use `gaussians.width=0.9`. These are not
yet the defaults in `base.yaml`.

## Open points

- Make the settings above the defaults; record held-out PSNR during training to see how many
  steps are needed (the training curve flattens after about 500 steps, *inferred*).
- Time the flat-top kernel alone, and run it for 1000 steps.
- The renderer (pure PyTorch, 0.6 s a view at 600x340) limits speed; a Metal kernel is the
  largest remaining lever.
- Memory: 14.7 GB at full resolution on a 16 GB machine.
- Equal-recipe comparison against uniform 1 cm and 2 cm maps.
- The probe scripts used for sections 1-3, 5 and 6 were kept outside the repository.
