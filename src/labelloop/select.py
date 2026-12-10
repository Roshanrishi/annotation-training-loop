"""Choose which unlabelled frames to send for annotation next."""

from __future__ import annotations

import numpy as np
import torch


def uncertainty_scores(heatmaps: torch.Tensor, low: float = 0.1) -> np.ndarray:
    """Per-frame uncertainty from the model's class heatmaps.

    Sums the binary entropy of every local peak above ``low``. A frame full of
    peaks the model is unsure about (p near 0.5) scores high. A frame with only
    confident detections or empty background scores low.
    """
    p = heatmaps.clamp(1e-6, 1 - 1e-6)
    peaks = (p == torch.nn.functional.max_pool2d(p, 3, 1, 1)) & (p > low)
    entropy = -(p * p.log2() + (1 - p) * (1 - p).log2())
    return (entropy * peaks).flatten(1).sum(1).numpy()


def select(strategy: str, pool_ids: list[str], budget: int, heatmaps: torch.Tensor | None = None,
           rng: np.random.Generator | None = None) -> list[str]:
    if budget >= len(pool_ids):
        return list(pool_ids)
    if strategy == "random" or heatmaps is None:
        rng = rng or np.random.default_rng(0)
        return [pool_ids[i] for i in rng.choice(len(pool_ids), budget, replace=False)]
    if strategy == "uncertainty":
        scores = uncertainty_scores(heatmaps)
        return [pool_ids[i] for i in np.argsort(-scores)[:budget]]
    raise ValueError(f"unknown strategy {strategy!r}")
