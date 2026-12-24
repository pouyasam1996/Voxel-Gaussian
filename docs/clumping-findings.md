# Gaussians clump during training: findings (2026-12-24)

After training on voxel-slam's hybrid map, flat surfaces (the white desk) show a net of thin dark
cracks. Question: where do they come from, and does limiting how far a Gaussian moves remove them?

**Answer:** they come from training. The Gaussians start on a regular grid, pull together into
clumps and leave cracks between them. Limiting their movement makes the cracks thinner, but costs
0.75 dB. **Dropped, code not kept**: compared side by side in the splat viewer, neither the limits
nor 15 % wider Gaussians were judged an improvement worth having.

Setup unless a row says otherwise: TUM fr1_desk at the SLAM's poses, voxel-slam's 1 cm hybrid map
(207,020 Gaussians), 143 keyframes, 400 steps at 640x480, `gaussians.width=0.7
gaussians.opacity=0.99 render.depth=plane`, one run each. *Covered* = share of pixels with alpha
above 0.9. PSNR is over all pixels, with no brightness alignment. Explanations marked *inferred*
were not tested. Tables use 6, 10 or 30 held-out views; compare numbers only within one table.

## 1. The cracks come from movement

Run `2026-12-24_000813_base`, 6 views:

| Gaussians | covered | PSNR |
|---|---|---|
| before training | 97.7 % | 17.89 |
| after training | 93.3 % | 20.25 |
| trained, put back at their start positions | 97.3 % | 18.49 |
| trained, only the movement along the surface undone | 95.7 % | 19.18 |
| trained, only the movement off the surface undone | 94.0 % | 19.08 |

- They moved 7.7 mm (median) on a 10 mm grid: 5.1 mm along the surface, 3.7 mm off it.
- Movement also buys image quality: undoing it loses 1.8 dB. Part of that loss is because the
  colours were trained for the moved positions.
- Sizes barely change (median 7.00 -> 7.06 mm), so Gaussians do not grow to close the gaps.

**The anchor does not hold them.** `refine.anchor_radius` allows 1 voxel, but 28 % end up beyond
it. There the photo and depth losses pull about 7 times harder than the anchor (median, 4
keyframes), because its penalty is a mean over all Gaussians.

## 2. Hard limits on the movement

Tried in the training loop (`optimization/refine.py`), since removed: after every optimizer step,
split each Gaussian's move from its start into a part along the starting normal and the rest, cut
each at its own limit, and write the position back. Both limits 0.3 voxel (3 mm), run
`2026-12-24_123950_base`, everything else equal.
The aim, set before the run: at least 96 % covered and at most 0.2 dB lost, on the 6 views.

| | no limits | limits 3 mm |
|---|---|---|
| covered, 6 views | 93.3 % | **95.5 %** (missed) |
| PSNR, 6 views | **20.25** | 19.60 (missed) |
| covered, 30 views | 93.9 % | **95.6 %** (better in 30 of 30) |
| PSNR, 30 views | **19.45** | 18.71 (worse in 30 of 30) |
| SSIM, 30 views | **0.714** | 0.701 |
| depth error, 30 views | **3.75 cm** | 3.90 cm |
| PSNR / SSIM from the true poses, 30 views | 13.84 / 0.509 | 13.84 / 0.513 |
| distance to the reference surface, median | 10.3 mm | 10.2 mm |
| training time | 519 s | 529 s |

- The limits hold exactly: nothing moved more than 3.00 mm either way.
- In the images the cracks are thinner, not gone; the rest is slightly less sharp.
- From the true poses both score the same. The extra movement may therefore partly hide pose
  errors, which held-out views share with their neighbouring keyframes (*inferred*).

## 3. Wider Gaussians

The trained models drawn again with their two wide axes enlarged, no further training, 10 views:

| wide axes | no limits: covered / PSNR | limits 3 mm: covered / PSNR |
|---|---|---|
| x 1 | 92.5 % / 19.05 | 94.4 % / 18.40 |
| x 1.15 | **95.7 % / 18.65** | 96.8 % / 18.09 |
| x 1.3 | 97.0 % / 18.11 | 97.6 % / 17.67 |
| x 1.5 | 97.8 % / 17.36 | 98.0 % / 17.04 |

Without limits, 15 % wider is better on both counts than the limits (95.7 % / 18.65 against
94.4 % / 18.40). It still costs 0.4 dB here, where training could not adapt to the new size.

## 4. BAD SLAM's visibility rule on the starting Gaussians

BAD SLAM rejects a new surfel when fewer than n_min keyframes agree with it (n_C) or more see
through it than agree (n_V > n_C). Tested by counting over all 143 keyframes at their final poses, a
gap counting from 2 cm or 3 sigma of Kinect noise, without BAD SLAM's normal check. 6 views, no
training. *Floating* = share of measured pixels drawn in front of the sensor's depth by more than
that gap.

| start | removed | PSNR | floating | covered |
|---|---|---|---|---|
| hybrid map | - | 17.89 | 7.6 % | 97.7 % |
| hybrid, n_V > n_C removed | 11.3 % | 17.60 | 5.3 % | 96.8 % |
| hybrid, as many at random | 11.3 % | 17.53 | 7.0 % | 91.1 % |
| hybrid, full rule (n_min 3) | 26.3 % | 17.43 | 5.1 % | 95.1 % |
| surfel map | - | 16.95 | 18.3 % | 93.6 % |
| surfel map, n_V > n_C removed | 6.9 % | **17.13** | **8.5 %** | 92.2 % |
| surfel map, as many at random | 6.9 % | 16.96 | 17.7 % | 93.1 % |
| surfel map, full rule (n_min 3) | 8.2 % | 16.93 | 8.4 % | 91.6 % |

(Surfel map = voxel-slam's ElasticFusion-style map, 390,214 Gaussians, run `2026-12-24_101230_base`.)

- It halves the floaters of the surfel map. It does not help the hybrid map, and it is not a cure
  for the cracks.
- Use it before training only: removing violators from the trained models costs 1.2 dB on both.
- n_min = 3 alone rejects 20 % of the hybrid map, places few keyframes saw.

## Open points

- The cracks themselves are unsolved. Training with wider Gaussians from the start was not run.
- Limits looser off the surface, or splitting Gaussians where a crack opens: not tried.
- Whether the surfel map still gains after training from violators removed before it.
- One sequence, one run per setting; Replica not tested.
- The runs used a copy of `scripts/run_gaussians.py` that reads the SLAM's poses for a PLY map
  (the script itself assumes the true ones). That copy and the probe scripts are not in the
  repository.
