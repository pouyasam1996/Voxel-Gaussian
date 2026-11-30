"""SLAM step 2: keyframe tracker + local bundle adjustment, compared with the true trajectory.

Poses are estimated from scratch (frame 0 = identity); true poses are only used to measure.

  uv run python scripts/run_slam.py                                       # Replica room0, with BA
  uv run python scripts/run_slam.py --set slam.ba.enabled=false           # keyframes only (2a)
  uv run python scripts/run_slam.py --set slam.max_frames=300
  uv run python scripts/run_slam.py --experiment tum --set data.dataset=tum_fr1_desk

Run folder: gt.txt, slam.txt (every frame), keyframes.txt (TUM format), results.yaml,
trajectories.png, surface.ply (our voxel map) and surface_true_poses.ply (the same keyframes
fused with the true poses; results.yaml compares the two), map.pt (voxel map + poses, read by
scripts/run_gaussians.py). Compare with step 1 (scripts/run_odometry.py) on the same frames.
Cross-check with evo:  evo_ape tum gt.txt slam.txt -a
"""

import os

# One OpenMP thread, so that runs repeat exactly. OpenMP is the library Open3D uses to split
# its work over CPU cores; with several threads, each sums its own share of the pixels and the
# shares are added in whatever order the threads finish. Floating-point sums depend slightly on
# that order, so the dense alignment differed by ~1e-9 between runs, and tracking amplified it
# into a different trajectory (ATE 1.08 vs 1.12 cm, same seed). One thread was no slower on
# these image sizes. Must be set before Open3D (or torch) loads: OpenMP reads it once at start.
# setdefault: an OMP_NUM_THREADS already set in the shell still wins.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import math
import time
from collections import Counter

import numpy as np
import torch
import yaml

from voxel_gaussian.common.config import config_from_args, config_parser
from voxel_gaussian.common.device import get_device
from voxel_gaussian.common.env import data_root
from voxel_gaussian.common.run import start_run
from voxel_gaussian.datasets.sequence import load_sequence
from voxel_gaussian.eval.geometry import surface_errors
from voxel_gaussian.eval.report import plot_trajectories, print_table
from voxel_gaussian.eval.trajectory import align_rigid, ate, path_length_m, rpe, save_tum
from voxel_gaussian.slam.schema import TrackingStatus
from voxel_gaussian.slam.tracker import Tracker
from voxel_gaussian.tsdf.surface import extract_points, save_ply
from voxel_gaussian.tsdf.volume import TSDFVolume

# --- Settings: yamls/base.yaml, then the --experiment file, then --set overrides.
# start_run makes a new, time-stamped run folder and saves the final settings into it.
arguments = config_parser(__doc__).parse_args()
config = config_from_args(arguments)
run_folder = start_run(config, arguments.experiment, arguments.set)
slam_config = config.slam

# ------------------------------------------------------------------ input frames

# The dataset's RGB-D images, camera intrinsics, timestamps and true (ground-truth) poses.
image_sequence = load_sequence(config.dataset, data_root() / config.dataset.path)
# Images are shrunk by this whole factor (every n-th pixel) to at most slam.max_width wide.
image_downscale = max(1, math.ceil(config.dataset.width / slam_config.max_width))
# smaller images need intrinsics (focal length, image centre) scaled the same way
intrinsics = image_sequence.intrinsics.scaled(image_downscale)
# Dataset frame numbers used in this run (every frame_step-th, at most max_frames of them);
# a frame's position in this list is its SLAM index.
frame_numbers = list(range(0, len(image_sequence), slam_config.frame_step))[
    : slam_config.max_frames
]
# True poses are only used to measure the error afterwards, never fed to the tracker.
true_poses = image_sequence.gt_poses[frame_numbers]
timestamps = image_sequence.timestamps[frame_numbers]
save_tum(run_folder / "gt.txt", timestamps, true_poses)
# Label for this run in results.yaml and the plot: with bundle adjustment / keyframes only
method_name = "slam_ba" if slam_config.ba.enabled else "slam_kf"
print(
    f"{config.dataset.name}: {len(frame_numbers)} frames, "
    f"{intrinsics.width}x{intrinsics.height} px, "
    f"true path {path_length_m(true_poses):.2f} m, {method_name} -> {run_folder}"
)

# ------------------------------------------------------------------ tracking

device = get_device()  # GPU if available; used by the voxel map
tracker = Tracker(intrinsics, slam_config, config.tsdf, device)
# Time of ordinary frames only: keyframes are much slower (bundle adjustment, fusion) and
# are timed separately by the tracker (tracker.keyframe_ms).
tracking_ms_per_frame = []
# Time of EVERY frame, keyframes included (whole-run speed). The tracker's stage timer waits
# for the GPU at the end of each stage, so queued GPU work is inside these times.
all_frames_ms = []
for frame_index, frame_number in enumerate(frame_numbers):
    color, depth = image_sequence.read(frame_number, image_downscale)
    start_time = time.perf_counter()
    _, became_keyframe = tracker.process(color, depth)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    all_frames_ms.append(elapsed_ms)
    if not became_keyframe:  # the first frame always becomes a keyframe
        tracking_ms_per_frame.append(elapsed_ms)
    # progress line every 200 frames
    if frame_index % 200 == 0 and frame_index:
        lost_frames = sum(record.status == TrackingStatus.LOST for record in tracker.frames)
        print(
            f"  frame {frame_index}/{len(frame_numbers)}: "
            f"{len(tracker.map.keyframes)} keyframes, "
            f"{len(tracker.map.points)} points, {lost_frames} lost, "
            f"{np.median(tracking_ms_per_frame or [np.nan]):.1f} ms/frame, "
            f"{np.median(tracker.keyframe_ms):.0f} ms/keyframe"
        )

tracker.finish()  # fuse the keyframes still being optimized at the end

# ------------------------------------------------------------------ trajectory accuracy

# Read the poses only now, after tracking: bundle adjustment kept correcting keyframes until
# the end, and every frame's pose follows its keyframe.
estimated_poses = tracker.poses()
keyframe_indices, keyframe_poses = tracker.keyframe_poses()  # indices into frame_numbers
save_tum(run_folder / "slam.txt", timestamps, estimated_poses)
save_tum(run_folder / "keyframes.txt", timestamps[keyframe_indices], keyframe_poses)
# ATE (absolute trajectory error): distance to the true path after the best rigid
# alignment of the two (SLAM starts at the origin, the dataset doesn't).
# RPE (relative pose error): error of each frame-to-frame motion, i.e. local drift.
absolute_error = ate(estimated_poses, true_poses)
relative_error = rpe(estimated_poses, true_poses)
keyframe_absolute_error = ate(keyframe_poses, true_poses[keyframe_indices])

# How each frame was tracked (pnp, dense, reloc, lost, ...), counted.
# Plain strings as keys: yaml.safe_dump cannot write enum members.
status_counts = Counter(record.status.value for record in tracker.frames)
# empty entries are keyframes where bundle adjustment had nothing to optimize
bundle_adjustment_runs = [stats for stats in tracker.bundle_adjustment_stats if stats]
# Everything below goes into results.yaml; the key names stay fixed so runs can be compared.
result = {
    "frames": len(frame_numbers),
    "keyframes": len(keyframe_indices),
    "points": len(tracker.map.points),
    "lost": status_counts.get(TrackingStatus.LOST.value, 0),
    "status": dict(status_counts),
    "ate_rmse_cm": absolute_error["rmse_cm"],
    "ate_max_cm": absolute_error["max_cm"],
    "kf_ate_rmse_cm": keyframe_absolute_error["rmse_cm"],
    "rpe_trans_cm": relative_error["trans_rmse_cm"],
    "rpe_rot_deg": relative_error["rot_rmse_deg"],
    "frame_ms_median": float(np.median(tracking_ms_per_frame))
    if tracking_ms_per_frame
    else float("nan"),
    "keyframe_ms_median": float(np.median(tracker.keyframe_ms)),
    "dense_links_ok_failed": list(tracker.dense_links),
    # M4: share of the orb.spread_cells grid holding at least one feature, mean over frames
    "feature_cells_occupied": float(np.mean(tracker.extract_features.occupied_cells)),
    # depth refinement: step lengths rejected because they raised the error (halved instead)
    "refine_rejected_steps": tracker.refine_rejected_steps,
    # whole-run speed: all time in tracker.process() / frames, keyframes included, and the
    # time 95% of frames stay under (the slowest 5% are above it)
    "seed": slam_config.seed,
    "ms_per_frame_all": float(np.sum(all_frames_ms) / len(all_frames_ms)),
    "frame_ms_p95_all": float(np.percentile(all_frames_ms, 95)),
}
# Time per stage (src/voxel_gaussian/slam/timing.py): calls, median ms per call, and share of
# the parent stage's total; "<parent>.unaccounted" = share of the parent no stage covers.
result["timing"] = {
    "total_ms": float(np.sum(all_frames_ms)),
    "finish_ms": tracker.finish_ms,  # final fusion after the last frame, not in the stages
    "stages": tracker.timer.summary(float(np.sum(all_frames_ms))),
}
if slam_config.ba.enabled and slam_config.reuse.enabled:  # coming back to mapped areas
    reuse_stats = tracker.reuse
    result["reuse"] = {
        "tried": reuse_stats["tried"],
        "accepted": reuse_stats["accepted"],
        "merged_points": reuse_stats["merged"],
        "correction_cm_median": float(np.median(reuse_stats["correction_cm"]))
        if reuse_stats["correction_cm"]
        else 0.0,
    }
# How many keyframes see each map point, on average: more = more ties for bundle adjustment.
result["cameras_per_point_mean"] = (
    float(np.mean([len(point.sightings) for point in tracker.map.points.values()]))
    if tracker.map.points
    else 0.0
)
# Map size at the end (M5 merges duplicates and deletes unreliable points).
result["map_points_final"] = len(tracker.map.points)
if slam_config.points.merge or slam_config.points.cull:
    result["points"] = dict(tracker.points_stats)
if slam_config.share.enabled:  # sharing points by position (slam.share)
    share_stats = tracker.share_stats
    result["share"] = {
        **share_stats,
        "attached_old_per_keyframe": share_stats["attached_old"] / len(keyframe_indices),
        "attached_recent_per_keyframe": share_stats["attached_recent"] / len(keyframe_indices),
    }
if slam_config.share.enabled:
    duplicate_kinds = list(tracker.duplicate_candidates.values())
    result["share"]["duplicate_candidates"] = {
        "duplicate": duplicate_kinds.count("duplicate"),
        "drift_copy": duplicate_kinds.count("drift_copy"),
    }
if slam_config.share.enabled and slam_config.share.matcher == "icp":
    # the drift correction used for old points, per keyframe, by where it came from:
    # voxel (the voxel-map alignment), features (confident old matches), none
    drift_by_source = {}
    for source in ("voxel", "features", "none"):
        entries = [entry for entry in tracker.share_drift if entry["source"] == source]
        drift_by_source[source] = {
            "keyframes": len(entries),
            "drift_cm_median": float(np.median([entry["drift_cm"] for entry in entries]))
            if entries
            else 0.0,
            "drift_deg_median": float(np.median([entry["drift_deg"] for entry in entries]))
            if entries
            else 0.0,
        }
    result["share"]["drift"] = drift_by_source
if slam_config.tracker.track_by_projection:  # M3: attempt 1 by position against the local map
    result["projection"] = dict(tracker.projection_stats)
if slam_config.share.truth_check and tracker.tie_records:
    # Judge every recorded sighting with the TRUE poses: lift the new feature and the point's
    # first feature to 3D with their keyframes' true poses and their measured depth. The same
    # physical point gives (nearly) the same position. Depth noise alone moves some correct
    # ties past 5 cm on real sensors, so compare groups with each other (and with "tracking",
    # the sightings from ordinary tracking) rather than reading the rates as absolute.
    def true_position(keyframe_id: int, feature_index: int) -> np.ndarray:
        keyframe = tracker.map.keyframes[keyframe_id]
        (u, v) = keyframe.features.pixels[feature_index]
        depth = keyframe.features.depth[feature_index]
        camera_point = intrinsics.backproject(np.array([u]), np.array([v]), np.array([depth]))[0]
        true_pose = true_poses[keyframe.frame]
        return true_pose[:3, :3] @ camera_point + true_pose[:3, 3]

    tie_errors = np.array(
        [
            np.linalg.norm(
                true_position(record["keyframe"], record["feature"])
                - true_position(record["first_keyframe"], record["first_feature"])
            )
            for record in tracker.tie_records
        ]
    )

    def truth_summary(selected: np.ndarray) -> dict:
        errors = tie_errors[selected]
        return {
            "count": len(errors),
            "over_5cm": float(np.mean(errors > 0.05)) if len(errors) else float("nan"),
            "over_10cm": float(np.mean(errors > 0.10)) if len(errors) else float("nan"),
        }

    sources = np.array([record["source"] for record in tracker.tie_records])
    ties = np.array([record["tie"] for record in tracker.tie_records])
    distances = np.array([record["pixel_distance"] for record in tracker.tie_records])
    shared = sources != "tracking"
    truth = {"tracking (baseline)": truth_summary(sources == "tracking")}
    truth["share, all"] = truth_summary(shared)
    for source in ["recent", "old"]:
        truth[f"share, {source}"] = truth_summary(sources == source)
    for low, high in [(0, 3), (3, 6), (6, 10), (10, 20)]:
        in_band = shared & (distances >= low) & (distances < high)
        truth[f"share, {low}-{high} px"] = truth_summary(in_band)
    for tie in ["clear", "duplicate", "drift_copy"]:
        truth[f"share, tie {tie}"] = truth_summary(shared & (ties == tie))
    result["share_truth"] = truth
if tracker.bundle_adjustment is not None and slam_config.ba.depth_check:
    # per distance band: depth / pixel errors after each solve vs the noise the model assumes
    result["ba_depth_check"] = tracker.bundle_adjustment.depth_check_summary()
if tracker.revisit is not None:  # revisit search through the voxel map (slam.revisit)
    revisit_stats = tracker.revisit.stats
    result["revisit"] = {
        # how far keyframes got: had candidates -> passed the geometric check -> confirmed
        "checked": revisit_stats.checked,
        "candidates": revisit_stats.candidates,
        "passed": revisit_stats.passed,
        "confirmed": revisit_stats.confirmed,
        # why candidates or keyframes were turned down
        "few_matches": revisit_stats.few_matches,
        "too_large": revisit_stats.too_large,
        "disagree": revisit_stats.disagree,
        # what a confirmed revisit did
        "linked_keyframes": revisit_stats.linked,
        "linked_points": revisit_stats.points,
        "merged_points": revisit_stats.merged,
        "cut_links": revisit_stats.cut_links,
        "correction_cm_median": float(np.median(revisit_stats.correction_cm))
        if revisit_stats.correction_cm
        else 0.0,
        # each confirmed revisit: keyframe, frame index and correction (cm)
        "events": [
            {key: float(value) if isinstance(value, float) else int(value)
             for key, value in event.items()}
            for event in revisit_stats.events
        ],
    }  # fmt: skip
if bundle_adjustment_runs:  # averages over all bundle adjustment runs
    result["ba"] = {
        "ms_median": float(np.median([run["ms"] for run in bundle_adjustment_runs])),
        "window_mean": float(np.mean([run["window"] for run in bundle_adjustment_runs])),
        "points_mean": float(np.mean([run["points"] for run in bundle_adjustment_runs])),
        "removed_sightings": int(sum(run["removed"] for run in bundle_adjustment_runs)),
        # weighted error of the dense links after optimization: ~6 if dense_link_sigma is right
        "link_chi2_mean": float(np.nanmean([run["link_chi2"] for run in bundle_adjustment_runs])),
    }
    if slam_config.ba.solver == "incremental":  # M7: solver errors (should be 0)
        result["ba"]["failed_updates"] = int(bundle_adjustment_runs[-1].get("failed_updates", 0))

# ------------------------------------------------------------------ voxel map

if tracker.mapper is not None:  # only when the voxel map is switched on (slam.map.enabled)
    mapper, tsdf_config = tracker.mapper, config.tsdf
    # Our surface: points on the voxel map built from the SLAM poses.
    surface_points, surface_colors, surface_normals = extract_points(
        mapper.volume, tsdf_config.min_weight
    )
    save_ply(run_folder / "surface.ply", surface_points, surface_colors, surface_normals)
    # Reference: the same keyframe images fused with their TRUE poses. Comparing with it
    # measures only what pose errors do to the surface (same images, same voxel size).
    # (same depth weighting as ours, so only the poses differ)
    reference_volume = TSDFVolume.from_config(tsdf_config, device)
    for keyframe in tracker.map.keyframes:
        reference_volume.integrate(
            keyframe.depth,
            keyframe.color.astype(np.float32) / 255.0,
            true_poses[keyframe.frame],
            intrinsics,
        )
    reference_points, reference_colors, reference_normals = extract_points(
        reference_volume, tsdf_config.min_weight
    )
    save_ply(
        run_folder / "surface_true_poses.ply", reference_points, reference_colors, reference_normals
    )
    # The map and poses for the Gaussians (scripts/run_gaussians.py). Positions in `frames`
    # (this run's frame list) index `poses`; frames[k] is the dataset frame number.
    torch.save(
        {
            "tsdf": mapper.volume.state(),
            "frames": list(frame_numbers),
            "poses": torch.from_numpy(estimated_poses),
            "keyframes": list(keyframe_indices),
            "stride": image_downscale,
        },
        run_folder / "map.pt",
    )
    # Our map is in SLAM's frame (frame 0 = origin), the reference in the dataset's: move ours
    # onto it with the rigid alignment of the keyframe positions (like ATE does), then compare.
    rotation, translation = align_rigid(
        keyframe_poses[:, :3, 3], true_poses[keyframe_indices][:, :3, 3]
    )
    # accuracy: how far our points are from the reference surface;
    # completeness: how far reference points are from ours (missing surface)
    surface_accuracy = surface_errors(
        surface_points.cpu().numpy() @ rotation.T + translation, reference_points.cpu().numpy()
    )
    # How often aligning a new keyframe to the voxel map (ICP) was tried / accepted / rejected
    icp_counts = mapper.stats["icp"]
    result["map"] = {
        **surface_accuracy,
        "memory_mb": mapper.volume.memory_mb(),
        "fused": mapper.stats["fused"],
        "refused_after_move": mapper.stats["refused"],
        # fused keyframes whose block records don't match the blocks at their fused pose
        # (should be 0; before fix 1.1 every re-fused keyframe counted here)
        "block_index_stale": mapper.stale_block_records(tracker.map),
        "fuse_ms_median": float(np.median(mapper.stats["fuse_ms"])),
        "icp_tried": icp_counts["tried"],
        "icp_accepted": icp_counts["accepted"],
        "icp_low_overlap": icp_counts["low_overlap"],
        "icp_too_large": icp_counts["too_large"],
        "icp_dropped_by_ba": int(sum(run.get("map_dropped", 0) for run in bundle_adjustment_runs)),
        "icp_correction_cm_median": float(np.median(mapper.icp_correction_cm or [0.0])),
        "icp_rms_mm_median": float(np.median(mapper.icp_rms_mm or [0.0])),
        "icp_iterations_mean": float(np.mean(mapper.icp_iterations or [0.0])),
    }

# ------------------------------------------------------------------ report

with open(run_folder / "results.yaml", "w") as results_file:
    yaml.safe_dump({method_name: result}, results_file, sort_keys=False)
# Left: top view of the true path and ours (aligned). Right: position error of every frame.
plot_trajectories(
    run_folder / "trajectories.png",
    true_poses[:, :3, 3],
    {method_name: absolute_error["aligned_xyz"]},
    {method_name: absolute_error["errors_cm"]},
)
# Summary on the terminal: the main numbers as a table, then each section's details.
print_table(
    {method_name: result},
    ["keyframes", "lost", "ate_rmse_cm", "kf_ate_rmse_cm", "rpe_rot_deg", "frame_ms_median"],
)
print(f"keyframe_ms_median {result['keyframe_ms_median']:.0f}")
print(
    f"all frames: {result['ms_per_frame_all']:.1f} ms/frame, "
    f"slowest 5% above {result['frame_ms_p95_all']:.1f} ms (scripts/compare_runs.py for stages)"
)
if bundle_adjustment_runs:
    print("bundle adjustment:", result["ba"])
if "reuse" in result:
    print("map reuse:", result["reuse"])
if "share" in result:
    print("share:", result["share"])
if "projection" in result:
    print("tracking by projection:", result["projection"])
if "points" in result:
    print(f"map points: {result['map_points_final']}, clean-up: {result['points']}")
if "share_truth" in result:
    print("share truth check (share of ties over 5 cm / 10 cm off, true poses):")
    for group, values in result["share_truth"].items():
        print(
            f"  {group:<24} n={values['count']:>7}"
            f"  {values['over_5cm']:.3f}  {values['over_10cm']:.3f}"
        )
if "ba_depth_check" in result:
    print("depth check:", result["ba_depth_check"])
if "revisit" in result:
    print("revisits:", {key: value for key, value in result["revisit"].items() if key != "events"})
if "map" in result:
    print(
        "voxel map:",
        {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in result["map"].items()
        },
    )
