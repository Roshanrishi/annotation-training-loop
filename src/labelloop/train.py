"""Train / evaluate the BEV detector, logging to MLflow when it is installed."""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from labelloop.data import CLASSES
from labelloop.model import BEVCenterNet, decode, loss_fn, make_targets


@dataclass
class TrainConfig:
    epochs: int = 12
    batch_size: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    seed: int = 0


def train(bev: np.ndarray, labels: list[list[dict]], cfg: TrainConfig = TrainConfig(),
          model: BEVCenterNet | None = None) -> BEVCenterNet:
    torch.manual_seed(cfg.seed)
    model = model or BEVCenterNet()
    x = torch.from_numpy(bev)
    hm, size, mask = make_targets(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(1, int(np.ceil(len(x) / cfg.batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    g = torch.Generator().manual_seed(cfg.seed)
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:          # BatchNorm needs >1 sample
                continue
            # random flips keep the BEV geometry valid and act as augmentation
            xb, hb, sb, mb = x[idx], hm[idx], size[idx], mask[idx]
            if torch.rand(1, generator=g) < 0.5:
                xb, hb, sb, mb = xb.flip(-1), hb.flip(-1), sb.flip(-1), mb.flip(-1)
            loss = loss_fn(model(xb), (hb, sb, mb))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def predict(model: BEVCenterNet, bev: np.ndarray, threshold: float = 0.3,
            batch_size: int = 64) -> tuple[list[list[dict]], torch.Tensor]:
    """Returns (boxes per frame, sigmoid heatmaps)."""
    model.eval()
    boxes, heatmaps = [], []
    for i in range(0, len(bev), batch_size):
        hm, size = model(torch.from_numpy(bev[i:i + batch_size]))
        boxes += decode(hm, size, threshold)
        heatmaps.append(torch.sigmoid(hm))
    return boxes, torch.cat(heatmaps)


def evaluate(pred: list[list[dict]], truth: list[list[dict]], max_dist: float = 1.5) -> dict:
    """Greedy centre-distance matching per class: precision, recall, F1, and
    average precision over score thresholds."""
    scored = []          # (score, is_true_positive)
    n_true = sum(len(t) for t in truth)
    for p_boxes, t_boxes in zip(pred, truth):
        used = set()
        for p in sorted(p_boxes, key=lambda b: -b["score"]):
            best, best_d = None, max_dist
            for j, t in enumerate(t_boxes):
                if j in used or t["cls"] != p["cls"]:
                    continue
                d = np.hypot(p["x"] - t["x"], p["y"] - t["y"])
                if d <= best_d:
                    best, best_d = j, d
            if best is not None:
                used.add(best)
            scored.append((p["score"], best is not None))
    scored.sort(key=lambda s: -s[0])
    tp = np.cumsum([s[1] for s in scored]) if scored else np.array([0])
    fp = np.cumsum([not s[1] for s in scored]) if scored else np.array([0])
    recall = tp / max(n_true, 1)
    precision = tp / np.maximum(tp + fp, 1)
    # all-point interpolated AP
    ap, prev_r = 0.0, 0.0
    for k in range(len(recall)):
        ap += (recall[k] - prev_r) * precision[k:].max()
        prev_r = recall[k]
    p_final = float(precision[-1]) if scored else 0.0
    r_final = float(recall[-1]) if scored else 0.0
    f1 = 2 * p_final * r_final / (p_final + r_final) if p_final + r_final else 0.0
    return {"ap": round(float(ap), 4), "precision": round(p_final, 4),
            "recall": round(r_final, 4), "f1": round(f1, 4)}


@contextlib.contextmanager
def tracking(run_name: str, params: dict, tags: dict):
    """MLflow run if mlflow is importable, otherwise a no-op logger."""
    try:
        import mlflow
    except ImportError:
        yield lambda metrics, step=None: None
        return
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.set_tags(tags)
        yield lambda metrics, step=None: mlflow.log_metrics(metrics, step=step)


def train_and_eval(train_bev, train_labels, test_bev, test_labels, cfg: TrainConfig,
                   dataset_version: str, run_name: str) -> tuple[BEVCenterNet, dict]:
    with tracking(run_name, {**asdict(cfg), "train_frames": len(train_bev)},
                  {"dataset_version": dataset_version, "classes": ",".join(CLASSES)}) as log:
        t = time.perf_counter()
        model = train(train_bev, train_labels, cfg)
        pred, _ = predict(model, test_bev)
        metrics = evaluate(pred, test_labels) | {"train_seconds": round(time.perf_counter() - t, 1)}
        log(metrics)
    return model, metrics
