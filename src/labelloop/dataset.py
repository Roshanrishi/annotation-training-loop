"""Versioned training datasets.

A dataset version is a directory of BEV tensors + labels whose ID is the hash
of its contents, so the same data always gets the same version and every
model run can point at exactly what it was trained on. If DVC is installed
and the directory sits in a DVC repo, the version is also ``dvc add``-ed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from labelloop.data import Frame, rasterize


def publish(frames: list[Frame], labels: dict[str, list[dict]], root: str | Path,
            name: str, parent: str | None = None) -> dict:
    """Write frames + labels, return the manifest (``version`` = content hash)."""
    root = Path(root)
    tmp = root / f".tmp_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    h = hashlib.sha256()
    ids = sorted(f.frame_id for f in frames)
    by_id = {f.frame_id: f for f in frames}
    bev = np.stack([rasterize(by_id[i].points) for i in ids]).astype(np.float16)
    np.save(tmp / "bev.npy", bev)
    label_list = [labels[i] for i in ids]
    (tmp / "labels.json").write_text(json.dumps({"frame_ids": ids, "labels": label_list}))
    h.update(bev.tobytes())
    h.update(json.dumps(label_list, sort_keys=True).encode())
    version = h.hexdigest()[:12]

    manifest = {
        "name": name, "version": version, "parent": parent,
        "frames": len(ids), "objects": sum(len(l) for l in label_list),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
    dest = root / f"{name}@{version}"
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    manifest["path"] = str(dest)
    _dvc_add(dest)
    return manifest


def load(path: str | Path) -> tuple[np.ndarray, list[str], list[list[dict]], dict]:
    path = Path(path)
    bev = np.load(path / "bev.npy").astype(np.float32)
    lab = json.loads((path / "labels.json").read_text())
    return bev, lab["frame_ids"], lab["labels"], json.loads((path / "manifest.json").read_text())


def _dvc_add(path: Path) -> None:
    if shutil.which("dvc") is None:
        return
    try:
        subprocess.run(["dvc", "add", str(path)], check=True, capture_output=True,
                       cwd=path.parent)
    except (subprocess.CalledProcessError, OSError):
        pass  # not inside a DVC repo: content-hash versioning still applies
