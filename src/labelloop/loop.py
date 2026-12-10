"""The closed annotation -> training loop.

    select frames -> annotate (CVAT or simulated) -> validate labels
        -> publish versioned dataset -> train -> evaluate -> repeat

    labelloop simulate --strategy uncertainty --iterations 5
    labelloop compare --iterations 5          # uncertainty vs random, same budget
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from labelloop import dataset
from labelloop.data import CLASSES, Frame, make_pool, rasterize
from labelloop.select import select
from labelloop.train import TrainConfig, predict, train_and_eval
from labelloop.validate_labels import validate_batch

log = logging.getLogger("labelloop")


# ---------------------------------------------------------------- annotators

@dataclass
class SimulatedAnnotator:
    """Returns ground truth with realistic noise and occasional bad labels."""
    jitter_m: float = 0.1
    error_rate: float = 0.04
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(7))

    def __call__(self, frames: list[Frame]) -> dict[str, list[dict]]:
        out = {}
        for f in frames:
            boxes = [{**b, "x": b["x"] + self.rng.normal(0, self.jitter_m),
                      "y": b["y"] + self.rng.normal(0, self.jitter_m)} for b in f.boxes]
            if boxes and self.rng.random() < self.error_rate:
                kind = self.rng.integers(3)
                if kind == 0:
                    boxes[0] = {**boxes[0], "cls": boxes[0]["cls"].upper()}     # bad class name
                elif kind == 1:
                    boxes.append(dict(boxes[0]))                                # duplicate
                else:
                    boxes[0] = {**boxes[0], "l": boxes[0]["l"] * 4}             # wrong size
            out[f.frame_id] = boxes
        return out


def cvat_annotator(url: str, token: str, poll_s: float = 30):
    """Push frames to CVAT, wait for annotators to complete the task, pull labels."""
    from labelloop.cvat import CVATClient, render_bev_png

    client = CVATClient(url, token)

    def annotate(frames: list[Frame]) -> dict[str, list[dict]]:
        ids = [f.frame_id for f in frames]
        with tempfile.TemporaryDirectory() as d:
            paths = [render_bev_png(f.points, Path(d) / f"{f.frame_id}.png") for f in frames]
            task_id = client.create_task(f"labelloop_{int(time.time())}", CLASSES)
            client.upload_images(task_id, paths)
        log.info("CVAT task %s created with %d frames, waiting for completion", task_id, len(ids))
        while client._req("GET", f"/tasks/{task_id}").get("status") != "completed":
            time.sleep(poll_s)
        return client.fetch_labels(task_id, ids)

    return annotate


# ---------------------------------------------------------------- loop

def run_loop(strategy: str, pool: list[Frame], test: list[Frame], out_dir: Path,
             init_size: int, budget: int, iterations: int, annotator,
             cfg: TrainConfig) -> list[dict]:
    rng = np.random.default_rng(cfg.seed)
    by_id = {f.frame_id: f for f in pool}
    unlabeled = [f.frame_id for f in pool]
    labels: dict[str, list[dict]] = {}
    test_bev = np.stack([rasterize(f.points) for f in test])
    test_labels = [f.boxes for f in test]

    history, parent, model = [], None, None
    to_label = select("random", unlabeled, init_size, rng=rng)       # cold start
    for it in range(iterations):
        # annotate + quality gate
        batch = [by_id[i] for i in to_label]
        returned = annotator(batch)
        report = validate_batch(to_label, returned)
        accepted = [i for i in to_label if i in returned and i not in report.rejected_frames]
        for i in accepted:
            labels[i] = returned[i]
        unlabeled = [i for i in unlabeled if i not in set(to_label)]
        log.info("[%s] iter %d: %d sent, %d accepted, %d rejected by label QA",
                 strategy, it, len(to_label), len(accepted), len(report.rejected_frames))

        # publish a versioned dataset and train on exactly that version
        frames = [by_id[i] for i in labels]
        manifest = dataset.publish(frames, labels, out_dir / "datasets", f"{strategy}_it{it}", parent)
        parent = manifest["version"]
        bev, _ids, lab, _ = dataset.load(manifest["path"])
        model, metrics = train_and_eval(bev, lab, test_bev, test_labels, cfg,
                                        manifest["version"], f"{strategy}_it{it}")
        record = {"strategy": strategy, "iteration": it, "labeled_frames": len(labels),
                  "rejected_frames": len(report.rejected_frames),
                  "dataset_version": manifest["version"], **metrics}
        history.append(record)
        log.info("[%s] iter %d: %s", strategy, it, metrics)

        if it + 1 < iterations:
            pool_bev = np.stack([rasterize(by_id[i].points) for i in unlabeled])
            _, heatmaps = predict(model, pool_bev)
            to_label = select(strategy, unlabeled, budget, heatmaps, rng)

    (out_dir / f"history_{strategy}.json").write_text(json.dumps(history, indent=2))
    return history


def frames_to_reach(history: list[dict], target_ap: float) -> float | None:
    """Labelled frames needed to reach ``target_ap`` (linear interpolation)."""
    prev = None
    for h in history:
        if h["ap"] >= target_ap:
            if prev is None:
                return float(h["labeled_frames"])
            frac = (target_ap - prev["ap"]) / max(h["ap"] - prev["ap"], 1e-9)
            return prev["labeled_frames"] + frac * (h["labeled_frames"] - prev["labeled_frames"])
        prev = h
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="labelloop")
    ap.add_argument("command", choices=["simulate", "compare"])
    ap.add_argument("--strategy", choices=["uncertainty", "random"], default="uncertainty")
    ap.add_argument("--pool", type=int, default=2000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--init", type=int, default=100)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--annotator", choices=["simulated", "cvat"], default="simulated")
    ap.add_argument("--cvat-url", default=os.environ.get("CVAT_URL", "http://localhost:8080"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    pool, test = make_pool(args.pool, seed=1, prefix="p"), make_pool(args.test, seed=2, prefix="t")
    cfg = TrainConfig(epochs=args.epochs)
    args.out.mkdir(parents=True, exist_ok=True)

    def annotator():
        if args.annotator == "cvat":
            return cvat_annotator(args.cvat_url, os.environ["CVAT_TOKEN"])
        return SimulatedAnnotator()

    strategies = [args.strategy] if args.command == "simulate" else ["random", "uncertainty"]
    results = {s: run_loop(s, pool, test, args.out, args.init, args.budget, args.iterations,
                           annotator(), cfg) for s in strategies}

    print(f"\n{'frames':>7} " + " ".join(f"{s + ' AP':>15}" for s in strategies))
    for rows in zip(*results.values()):
        print(f"{rows[0]['labeled_frames']:>7} " + " ".join(f"{r['ap']:>15.3f}" for r in rows))
    if args.command == "compare":
        target = results["random"][-1]["ap"]
        need = frames_to_reach(results["uncertainty"], target)
        have = results["random"][-1]["labeled_frames"]
        if need is not None:
            print(f"\nuncertainty sampling reached random's final AP ({target:.3f}) with "
                  f"{need:.0f} frames vs {have}: {1 - need / have:.0%} fewer labels")
        else:
            print("\nuncertainty sampling did not reach random's final AP in this run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
