"""CenterNet-style BEV object detector (small enough to train on a CPU).

Input: (B, 3, 128, 128) BEV raster. Outputs per pixel at 1/2 resolution:
class heatmap (B, C, 64, 64) and box size (B, 2, 64, 64) in metres.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from labelloop.data import CLASSES, GRID, Grid

STRIDE = 2


def _block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class BEVCenterNet(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES), width: int = 32):
        super().__init__()
        self.backbone = nn.Sequential(
            _block(3, width), _block(width, width, 2),            # 64x64
            _block(width, 2 * width), _block(2 * width, 2 * width, 2),  # 32x32
            _block(2 * width, 2 * width),
        )
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                _block(2 * width, width))         # 64x64
        self.heatmap = nn.Conv2d(width, num_classes, 1)
        self.size = nn.Conv2d(width, 2, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)               # prior p=0.1

    def forward(self, x):
        f = self.up(self.backbone(x))
        return self.heatmap(f), self.size(f)


def make_targets(labels: list[list[dict]], grid: Grid = GRID, sigma: float = 1.0):
    """Gaussian heatmaps, size maps and centre masks at output resolution."""
    s = grid.size // STRIDE
    n, c = len(labels), len(CLASSES)
    hm = np.zeros((n, c, s, s), np.float32)
    size = np.zeros((n, 2, s, s), np.float32)
    mask = np.zeros((n, s, s), np.float32)
    yy, xx = np.mgrid[0:s, 0:s]
    for i, boxes in enumerate(labels):
        for b in boxes:
            px, py = grid.to_pixel(b["x"], b["y"])
            cx, cy = px / STRIDE, py / STRIDE
            k = CLASSES.index(b["cls"])
            g = np.exp(-((yy - cx) ** 2 + (xx - cy) ** 2) / (2 * sigma ** 2))
            hm[i, k] = np.maximum(hm[i, k], g)
            ix, iy = int(cx), int(cy)
            if 0 <= ix < s and 0 <= iy < s:
                hm[i, k, ix, iy] = 1.0
                size[i, :, ix, iy] = (b["l"], b["w"])
                mask[i, ix, iy] = 1.0
    return torch.from_numpy(hm), torch.from_numpy(size), torch.from_numpy(mask)


def focal_loss(logits, target, alpha=2, beta=4):
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg_w = (1 - target) ** beta
    pos_loss = -(torch.log(p) * (1 - p) ** alpha * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** alpha * neg_w * (1 - pos)).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


def loss_fn(outputs, targets):
    hm_logits, size_pred = outputs
    hm, size, mask = targets
    l_hm = focal_loss(hm_logits, hm)
    m = mask.unsqueeze(1)
    l_size = (F.l1_loss(size_pred * m, size * m, reduction="sum") / m.sum().clamp(min=1))
    return l_hm + 0.1 * l_size


@torch.no_grad()
def decode(hm_logits, size_pred, threshold: float = 0.3, grid: Grid = GRID):
    """Peak extraction with 3x3 max-pool NMS. Returns per-frame box lists with scores."""
    p = torch.sigmoid(hm_logits)
    peaks = (p == F.max_pool2d(p, 3, 1, 1)) & (p >= threshold)
    out = []
    for i in range(p.shape[0]):
        boxes = []
        for k, ix, iy in torch.nonzero(peaks[i]).tolist():
            x, y = grid.to_metric((ix + 0.5) * STRIDE, (iy + 0.5) * STRIDE)
            l, w = size_pred[i, :, ix, iy].tolist()
            boxes.append({"cls": CLASSES[k], "x": float(x), "y": float(y),
                          "l": max(l, 0.3), "w": max(w, 0.3), "score": float(p[i, k, ix, iy])})
        out.append(boxes)
    return out
