"""Time spent per stage of the SLAM pipeline, for results.yaml.

Stages have dotted names; a stage's parent is its name without the last part
("keyframe.ba.solve" -> "keyframe.ba"; "frame.extract" -> "frame", which is not itself timed
and means the whole of Tracker.process()). Each `with timer(name):` adds one sample (ms).

Share = the stage's total time / its parent's total time (totals, not medians: medians don't
add up). Per parent, `unaccounted` = the share of its time no child stage covers; small means
the stages cover the work.

On a GPU, work is queued and runs later: without waiting for it, its time lands in whichever
stage happens to wait next. `sync` (e.g. torch.cuda.synchronize) is called before every clock
read, so each stage gets its own GPU time.
"""

import time
from contextlib import contextmanager

import numpy as np


class StageTimer:
    """Collects milliseconds per named stage."""

    def __init__(self, sync=None):
        self.sync = sync
        self.samples: dict[str, list[float]] = {}  # stage name -> one entry per call, ms
        self.active = True

    @contextmanager
    def __call__(self, name: str):
        if not self.active:
            yield
            return
        if self.sync is not None:
            self.sync()
        start_time = time.perf_counter()
        try:
            yield
        finally:
            if self.sync is not None:
                self.sync()
            self.samples.setdefault(name, []).append((time.perf_counter() - start_time) * 1000)

    @contextmanager
    def paused(self):
        """Nothing inside is recorded (e.g. the final fusion after the last frame)."""
        was_active, self.active = self.active, False
        try:
            yield
        finally:
            self.active = was_active

    def summary(self, frame_total_ms: float) -> dict:
        """{stage: {calls, median_ms, share}} plus {parent.unaccounted: share}, sorted by name.

        frame_total_ms: total time in Tracker.process(), the parent of the "frame.*" and
        "keyframe" stages."""
        totals = {name: float(np.sum(values)) for name, values in self.samples.items()}

        def parent_of(name: str) -> str:
            return name.rsplit(".", 1)[0] if "." in name else "frame"

        def total_of(name: str) -> float:
            return frame_total_ms if name == "frame" else totals.get(name, 0.0)

        stages = {}
        children_total: dict[str, float] = {}
        for name in sorted(self.samples):
            parent = parent_of(name)
            parent_total = total_of(parent)
            stages[name] = {
                "calls": len(self.samples[name]),
                "median_ms": float(np.median(self.samples[name])),
                "share": totals[name] / parent_total if parent_total > 0 else float("nan"),
            }
            children_total[parent] = children_total.get(parent, 0.0) + totals[name]
        for parent, covered in sorted(children_total.items()):
            parent_total = total_of(parent)
            if parent_total > 0:
                stages[f"{parent}.unaccounted"] = {"share": 1.0 - covered / parent_total}
        return stages
