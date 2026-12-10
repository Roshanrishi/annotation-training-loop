"""Minimal CVAT REST client: push BEV images as a task, pull rectangles back.

Annotators draw axis-aligned rectangles on bird's-eye-view renders; pixel
coordinates are converted back to metres here.

    client = CVATClient("http://localhost:8080", token=os.environ["CVAT_TOKEN"])
    task_id = client.create_task("batch_003", CLASSES)
    client.upload_images(task_id, image_paths)
    labels = client.fetch_labels(task_id, frame_ids)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from labelloop.data import GRID, Grid, rasterize


def render_bev_png(points: np.ndarray, path: str | Path, grid: Grid = GRID) -> Path:
    """Render a BEV image annotators can label (rows = x pixels, cols = y pixels)."""
    bev = rasterize(points, grid)
    rgb = np.stack([bev[1], bev[0] * 0.6, np.clip(bev[2], 0, 1)], axis=-1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(path)
    return Path(path)


def rect_to_box(points_px: list[float], cls: str, grid: Grid = GRID) -> dict:
    """CVAT rectangle [x1, y1, x2, y2] (image col/row) -> metric box."""
    c1, r1, c2, r2 = points_px
    x0, y0 = grid.to_metric(min(r1, r2), min(c1, c2))
    x1, y1 = grid.to_metric(max(r1, r2), max(c1, c2))
    return {"cls": cls, "x": float((x0 + x1) / 2), "y": float((y0 + y1) / 2),
            "l": float(x1 - x0), "w": float(y1 - y0)}


def box_to_rect(box: dict, grid: Grid = GRID) -> list[float]:
    """Inverse of rect_to_box, used to pre-annotate with model predictions."""
    r0, c0 = grid.to_pixel(box["x"] - box["l"] / 2, box["y"] - box["w"] / 2)
    r1, c1 = grid.to_pixel(box["x"] + box["l"] / 2, box["y"] + box["w"] / 2)
    return [float(c0), float(r0), float(c1), float(r1)]


class CVATClient:
    def __init__(self, base_url: str, token: str, session=None, timeout: float = 30):
        import requests

        self.base = base_url.rstrip("/")
        self.s = session or requests.Session()
        self.s.headers["Authorization"] = f"Token {token}"
        self.timeout = timeout

    def _req(self, method: str, path: str, **kw):
        r = self.s.request(method, f"{self.base}/api{path}", timeout=self.timeout, **kw)
        r.raise_for_status()
        return r.json() if r.content else {}

    def create_task(self, name: str, classes: list[str], project_id: int | None = None) -> int:
        body = {"name": name, "labels": [{"name": c} for c in classes]}
        if project_id:
            body = {"name": name, "project_id": project_id}
        return self._req("POST", "/tasks", json=body)["id"]

    def upload_images(self, task_id: int, paths: list[str | Path], wait_s: float = 300) -> None:
        files = {f"client_files[{i}]": (Path(p).name, open(p, "rb"), "image/png")
                 for i, p in enumerate(paths)}
        try:
            self._req("POST", f"/tasks/{task_id}/data", files=files,
                      data={"image_quality": 100, "sorting_method": "natural"})
        finally:
            for _, fh, _ in files.values():
                fh.close()
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            status = self._req("GET", f"/tasks/{task_id}/status")
            if status.get("state") == "Finished":
                return
            if status.get("state") == "Failed":
                raise RuntimeError(f"CVAT upload failed: {status.get('message')}")
            time.sleep(2)
        raise TimeoutError("CVAT did not finish processing the upload")

    def label_names(self, task_id: int) -> dict[int, str]:
        res = self._req("GET", "/labels", params={"task_id": task_id, "page_size": 100})
        return {lab["id"]: lab["name"] for lab in res["results"]}

    def fetch_labels(self, task_id: int, frame_ids: list[str],
                     grid: Grid = GRID) -> dict[str, list[dict]]:
        """Return {frame_id: [box, ...]} for every frame CVAT reports."""
        names = self.label_names(task_id)
        ann = self._req("GET", f"/tasks/{task_id}/annotations")
        out: dict[str, list[dict]] = {fid: [] for fid in frame_ids}
        for shape in ann.get("shapes", []):
            if shape["type"] != "rectangle" or shape["frame"] >= len(frame_ids):
                continue
            out[frame_ids[shape["frame"]]].append(
                rect_to_box(shape["points"], names.get(shape["label_id"], "?"), grid))
        return out
