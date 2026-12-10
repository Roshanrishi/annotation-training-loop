"""Quality gate for a batch of returned labels. Bad batches never reach training."""

from __future__ import annotations

from dataclasses import dataclass, field

from labelloop.data import CLASSES, GRID, SIZES, Grid


@dataclass
class LabelReport:
    frames_expected: int
    frames_labelled: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected_frames: set[str] = field(default_factory=set)

    @property
    def error_rate(self) -> float:
        return len(self.rejected_frames) / max(self.frames_expected, 1)

    def accepted(self, max_error_rate: float = 0.05) -> bool:
        """Accept the batch if few enough frames are bad; bad frames are dropped."""
        return (self.frames_labelled == self.frames_expected
                and self.error_rate <= max_error_rate)


def iou(a: dict, b: dict) -> float:
    ax0, ax1, ay0, ay1 = a["x"] - a["l"] / 2, a["x"] + a["l"] / 2, a["y"] - a["w"] / 2, a["y"] + a["w"] / 2
    bx0, bx1, by0, by1 = b["x"] - b["l"] / 2, b["x"] + b["l"] / 2, b["y"] - b["w"] / 2, b["y"] + b["w"] / 2
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    union = a["l"] * a["w"] + b["l"] * b["w"] - inter
    return inter / union if union > 0 else 0.0


def validate_batch(expected_ids: list[str], labels: dict[str, list[dict]],
                   grid: Grid = GRID, size_tolerance: float = 0.6) -> LabelReport:
    """Check class names, box geometry, duplicates and frame coverage."""
    report = LabelReport(len(expected_ids), len(set(labels) & set(expected_ids)))

    missing = [f for f in expected_ids if f not in labels]
    extra = [f for f in labels if f not in set(expected_ids)]
    if missing:
        report.errors.append(f"{len(missing)} frame(s) returned without labels: {missing[:5]}")
    if extra:
        report.errors.append(f"{len(extra)} unexpected frame(s) in export: {extra[:5]}")

    for fid in expected_ids:
        boxes = labels.get(fid)
        if boxes is None:
            continue
        if not boxes:
            report.warnings.append(f"{fid}: no objects labelled (check for misses)")
        for i, b in enumerate(boxes):
            problem = None
            if b.get("cls") not in CLASSES:
                problem = f"unknown class {b.get('cls')!r}"
            elif not (-grid.extent <= b["x"] < grid.extent and -grid.extent <= b["y"] < grid.extent):
                problem = f"box centre ({b['x']:.1f}, {b['y']:.1f}) outside sensor range"
            elif b["l"] <= 0.2 or b["w"] <= 0.2:
                problem = f"degenerate box {b['l']:.2f} x {b['w']:.2f} m"
            else:
                l, w, _ = SIZES[b["cls"]]
                if abs(b["l"] - l) > size_tolerance * l or abs(b["w"] - w) > size_tolerance * w:
                    problem = (f"{b['cls']} size {b['l']:.1f} x {b['w']:.1f} m implausible "
                               f"(expected ~{l} x {w})")
            if problem:
                report.errors.append(f"{fid} box {i}: {problem}")
                report.rejected_frames.add(fid)
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if boxes[i].get("cls") == boxes[j].get("cls") and iou(boxes[i], boxes[j]) > 0.7:
                    report.errors.append(f"{fid}: duplicate boxes {i} and {j}")
                    report.rejected_frames.add(fid)
    return report
