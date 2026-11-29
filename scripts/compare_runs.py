"""Compare SLAM runs (folders written by scripts/run_slam.py) in two tables.

  uv run python scripts/compare_runs.py <run folder> <run folder> ...

Table 1, one row per run: dataset, seed, ATE, keyframe ATE, RPE, lost frames, ms per frame
(all frames, keyframes included) and the slowest-5% frame time.
Table 2, one row per timed stage, one column per run: the stage's share of its parent stage
(see src/voxel_gaussian/slam/timing.py). Runs from before the timing was added show "-".

Reads config.yaml and results.yaml as plain YAML (not the strict config loader), so older
run folders without newer settings still load.
"""

import argparse
from pathlib import Path

import yaml


def revisit_count(result: dict):
    """Accepted returns to mapped areas: old map reuse, or confirmed revisits (slam.revisit)."""
    if "revisit" in result:
        return result["revisit"]["confirmed"]
    if "reuse" in result:
        return result["reuse"]["accepted"]
    return None


def load_run(folder: Path) -> dict:
    """{name, dataset, seed, result} of one run folder."""
    with open(folder / "config.yaml") as config_file:
        config = yaml.safe_load(config_file)
    with open(folder / "results.yaml") as results_file:
        results = yaml.safe_load(results_file)
    (result,) = results.values()  # one method per run: slam_ba or slam_kf
    return {
        "name": folder.name,
        "dataset": config["dataset"]["name"],
        "seed": config["slam"].get("seed"),
        "result": result,
    }


def cell(value, width: int) -> str:
    if value is None:
        return f"{'-':>{width}}"
    if isinstance(value, float):
        return f"{value:>{width}.3f}"
    return f"{value!s:>{width}}"


parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("folders", nargs="+", type=Path, help="run folders")
runs = [load_run(folder) for folder in parser.parse_args().folders]

# --- Table 1: accuracy and speed
columns = [
    ("ate_cm", "ate_rmse_cm"),
    ("kf_ate_cm", "kf_ate_rmse_cm"),
    ("rpe_cm", "rpe_trans_cm"),
    ("rpe_deg", "rpe_rot_deg"),
    ("lost", "lost"),
    ("ms/frame", "ms_per_frame_all"),
    ("p95_ms", "frame_ms_p95_all"),
    ("revisits", None),  # reuse accepted, or revisits confirmed (see revisit_count)
    ("cams/pt", "cameras_per_point_mean"),
]
name_width = max(len(run["name"]) for run in runs) + 2
dataset_width = max(len(run["dataset"]) for run in runs) + 2
print(
    f"{'run':<{name_width}}{'dataset':<{dataset_width}}{'seed':>6}"
    + "".join(f"{title:>11}" for title, _ in columns)
)
for run in runs:
    print(
        f"{run['name']:<{name_width}}{run['dataset']:<{dataset_width}}{cell(run['seed'], 6)}"
        + "".join(
            cell(run["result"].get(key) if key else revisit_count(run["result"]), 11)
            for _, key in columns
        )
    )

# --- Table 2: share of each stage in its parent stage, one column per run
stage_tables = [run["result"].get("timing", {}).get("stages", {}) for run in runs]
stage_names = sorted({name for stages in stage_tables for name in stages})
if stage_names:
    print()
    stage_width = max(len("stage (share of parent)"), *(len(name) for name in stage_names)) + 2
    run_titles = "".join(f"{f'run {k + 1}':>9}" for k in range(len(runs)))
    print(f"{'stage (share of parent)':<{stage_width}}" + run_titles)
    for name in stage_names:
        shares = [stages.get(name, {}).get("share") for stages in stage_tables]
        print(f"{name:<{stage_width}}" + "".join(cell(share, 9) for share in shares))
    print("run k = k-th folder in table 1")

# --- Table 3: depth check (slam.ba.depth_check), one block per run that has it
depth_runs = [
    (k + 1, run["result"]["ba_depth_check"])
    for k, run in enumerate(runs)
    if run["result"].get("ba_depth_check")
]
if depth_runs:
    print()
    print("depth check: measured error vs the noise the model assumes, per distance band")
    header = ["sightings", "depth_rms_mm", "depth_assumed_mm", "pixel_rms_px", "pixel_assumed_px"]
    print(f"{'run':>4}{'band':>8}" + "".join(f"{title:>18}" for title in header))
    for run_number, bands in depth_runs:
        for band, values in bands.items():
            print(
                f"{run_number:>4}{band:>8}" + "".join(cell(values.get(key), 18) for key in header)
            )
