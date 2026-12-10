"""Synthetic LiDAR frames with ground-truth boxes, and bird's-eye-view rasters.

Objects get sparser with range and frames vary in clutter, so some frames are
genuinely harder than others. That is what makes uncertainty sampling worth
testing against random sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLASSES = ["vehicle", "pedestrian", "equipment"]
# (length, width, height) in metres
SIZES = {"vehicle": (4.5, 2.0, 1.6), "pedestrian": (0.7, 0.7, 1.8), "equipment": (8.0, 3.5, 3.5)}


@dataclass(frozen=True)
class Grid:
    """BEV raster: x forward, y left, both in [-extent, extent)."""
    extent: float = 25.6
    resolution: float = 0.4
    z_min: float = -2.0
    z_max: float = 2.0

    @property
    def size(self) -> int:
        return int(round(2 * self.extent / self.resolution))

    def to_pixel(self, x, y):
        return ((np.asarray(x) + self.extent) / self.resolution,
                (np.asarray(y) + self.extent) / self.resolution)

    def to_metric(self, px, py):
        return (np.asarray(px) * self.resolution - self.extent,
                np.asarray(py) * self.resolution - self.extent)


GRID = Grid()


@dataclass
class Frame:
    frame_id: str
    points: np.ndarray                       # (N, 3) float32
    boxes: list[dict] = field(default_factory=list)   # {cls, x, y, l, w}


def _object_points(rng, cls, x, y, ground_z=-1.8):
    l, w, h = SIZES[cls]
    dist = np.hypot(x, y)
    n = max(3, int(rng.poisson(900 * (l * w) ** 0.5 / max(dist, 3) ** 1.3)))
    return np.c_[rng.uniform(x - l / 2, x + l / 2, n),
                 rng.uniform(y - w / 2, y + w / 2, n),
                 rng.uniform(ground_z, ground_z + h, n)]


def make_frame(rng: np.random.Generator, frame_id: str, grid: Grid = GRID) -> Frame:
    ext = grid.extent - 4
    n_ground = 4000
    xy = rng.uniform(-grid.extent, grid.extent, (n_ground, 2))
    pts = [np.c_[xy, rng.normal(-1.8, 0.03, n_ground)]]

    clutter = rng.integers(0, 8)                     # bushes / rocks: confusers
    for _ in range(clutter):
        cx, cy = rng.uniform(-ext, ext, 2)
        k = rng.integers(10, 80)
        pts.append(np.c_[rng.normal(cx, 0.6, k), rng.normal(cy, 0.6, k),
                         rng.uniform(-1.8, rng.uniform(-1.2, 0.2), k)])

    boxes: list[dict] = []
    for _ in range(rng.integers(1, 7)):
        cls = CLASSES[rng.choice(3, p=[0.5, 0.3, 0.2])]
        for _attempt in range(10):
            x, y = rng.uniform(-ext, ext, 2)
            if all(np.hypot(x - b["x"], y - b["y"]) > 6 for b in boxes):
                break
        l, w, _ = SIZES[cls]
        boxes.append({"cls": cls, "x": float(x), "y": float(y), "l": l, "w": w})
        pts.append(_object_points(rng, cls, x, y))

    return Frame(frame_id, np.vstack(pts).astype(np.float32), boxes)


def make_pool(n: int, seed: int = 0, prefix: str = "f") -> list[Frame]:
    rng = np.random.default_rng(seed)
    return [make_frame(rng, f"{prefix}{i:05d}") for i in range(n)]


def rasterize(points: np.ndarray, grid: Grid = GRID) -> np.ndarray:
    """(3, H, W) float32: occupancy, normalised max height, log point density."""
    s = grid.size
    px, py = grid.to_pixel(points[:, 0], points[:, 1])
    ix, iy = px.astype(np.int64), py.astype(np.int64)
    keep = (ix >= 0) & (ix < s) & (iy >= 0) & (iy < s)
    ix, iy, z = ix[keep], iy[keep], points[keep, 2]
    flat = ix * s + iy
    density = np.bincount(flat, minlength=s * s).reshape(s, s)
    height = np.full(s * s, grid.z_min, dtype=np.float32)
    np.maximum.at(height, flat, np.clip(z, grid.z_min, grid.z_max))
    height = ((height.reshape(s, s) - grid.z_min) / (grid.z_max - grid.z_min)).astype(np.float32)
    occ = (density > 0).astype(np.float32)
    return np.stack([occ, height * occ, np.log1p(density).astype(np.float32) / 4])
