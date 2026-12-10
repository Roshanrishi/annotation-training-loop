import json

import numpy as np
import pytest

from labelloop import dataset
from labelloop.cvat import CVATClient, box_to_rect, rect_to_box
from labelloop.data import GRID, make_frame, make_pool, rasterize
from labelloop.loop import SimulatedAnnotator, frames_to_reach, run_loop
from labelloop.validate_labels import validate_batch

torch = pytest.importorskip("torch")
from labelloop.model import BEVCenterNet, decode, make_targets  # noqa: E402
from labelloop.select import select, uncertainty_scores  # noqa: E402
from labelloop.train import TrainConfig, evaluate  # noqa: E402


def test_rasterize_shape_and_occupancy():
    f = make_frame(np.random.default_rng(0), "f0")
    bev = rasterize(f.points)
    assert bev.shape == (3, GRID.size, GRID.size)
    for b in f.boxes:                                # every object raises max height
        px, py = (int(v) for v in GRID.to_pixel(b["x"], b["y"]))
        assert bev[1, px - 2:px + 3, py - 2:py + 3].max() > 0.2
    assert bev[0].mean() < 0.5                       # mostly empty ground cells


def test_label_validation_catches_bad_labels():
    good = {"cls": "vehicle", "x": 1.0, "y": 2.0, "l": 4.5, "w": 2.0}
    labels = {
        "a": [good],
        "b": [{**good, "cls": "VEHICLE"}],
        "c": [good, dict(good)],
        "d": [{**good, "l": 18.0}],
        "e": [{**good, "x": 99.0}],
        "f": [],
    }
    r = validate_batch(list("abcdefg"), labels)
    assert r.rejected_frames == {"b", "c", "d", "e"}
    assert any("without labels" in e for e in r.errors)        # g missing
    assert any("no objects" in w for w in r.warnings)          # f empty
    assert not r.accepted()


def test_cvat_rect_roundtrip():
    box = {"cls": "equipment", "x": -3.2, "y": 7.6, "l": 8.0, "w": 3.5}
    back = rect_to_box(box_to_rect(box), "equipment")
    for k in "xylw":
        assert back[k] == pytest.approx(box[k], abs=1e-6)


class FakeResponse:
    def __init__(self, data):
        self._data, self.content = data, b"x"

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, routes):
        self.routes, self.headers, self.calls = routes, {}, []

    def request(self, method, url, **kw):
        path = url.split("/api", 1)[1]
        self.calls.append((method, path))
        return FakeResponse(self.routes[(method, path)])


def test_cvat_client_fetch_labels():
    box = {"cls": "vehicle", "x": 5.0, "y": -4.0, "l": 4.5, "w": 2.0}
    routes = {
        ("POST", "/tasks"): {"id": 12},
        ("GET", "/labels"): {"results": [{"id": 3, "name": "vehicle"}]},
        ("GET", "/tasks/12/annotations"): {"shapes": [
            {"type": "rectangle", "frame": 1, "label_id": 3, "points": box_to_rect(box)},
            {"type": "polygon", "frame": 0, "label_id": 3, "points": []}]},
    }
    session = FakeSession(routes)
    client = CVATClient("http://cvat", "tok", session=session)
    assert client.create_task("t", ["vehicle"]) == 12
    labels = client.fetch_labels(12, ["f0", "f1"])
    assert labels["f0"] == []
    assert labels["f1"][0]["x"] == pytest.approx(5.0)
    assert session.headers["Authorization"] == "Token tok"


def test_dataset_version_is_content_hash(tmp_path):
    frames = make_pool(4, seed=3)
    labels = {f.frame_id: f.boxes for f in frames}
    m1 = dataset.publish(frames, labels, tmp_path, "ds")
    m2 = dataset.publish(frames, labels, tmp_path, "ds_copy")
    assert m1["version"] == m2["version"]
    labels[frames[0].frame_id] = []
    assert dataset.publish(frames, labels, tmp_path, "ds")["version"] != m1["version"]
    bev, ids, lab, manifest = dataset.load(m1["path"])
    assert bev.shape[0] == 4 and manifest["frames"] == 4


def test_targets_decode_roundtrip():
    boxes = [[{"cls": "pedestrian", "x": 4.1, "y": -6.3, "l": 0.7, "w": 0.7}]]
    hm, size, mask = make_targets(boxes)
    logits = torch.logit(hm.clamp(1e-4, 1 - 1e-4))
    out = decode(logits, size, threshold=0.5)[0]
    assert len(out) == 1 and out[0]["cls"] == "pedestrian"
    assert np.hypot(out[0]["x"] - 4.1, out[0]["y"] + 6.3) < 0.8


def test_evaluate_perfect_and_empty():
    truth = [[{"cls": "vehicle", "x": 0, "y": 0, "l": 4.5, "w": 2}]]
    perfect = [[{**truth[0][0], "score": 0.9}]]
    assert evaluate(perfect, truth)["ap"] == 1.0
    assert evaluate([[]], truth)["recall"] == 0.0


def test_uncertainty_prefers_ambiguous_frames():
    hm = torch.zeros(3, 3, 64, 64)
    hm[0, 0, 10, 10] = 0.5      # ambiguous
    hm[1, 0, 10, 10] = 0.99     # confident
    scores = uncertainty_scores(hm)
    assert scores[0] > scores[1] and scores[2] == 0
    assert select("uncertainty", ["a", "b", "c"], 1, hm) == ["a"]


def test_loop_runs_end_to_end(tmp_path):
    pool, test = make_pool(40, seed=1, prefix="p"), make_pool(10, seed=2, prefix="t")
    hist = run_loop("uncertainty", pool, test, tmp_path, init_size=12, budget=8,
                    iterations=2, annotator=SimulatedAnnotator(error_rate=0.3),
                    cfg=TrainConfig(epochs=1, batch_size=8))
    assert [h["iteration"] for h in hist] == [0, 1]
    assert hist[1]["labeled_frames"] > hist[0]["labeled_frames"]
    assert hist[0]["rejected_frames"] > 0
    assert json.loads((tmp_path / "history_uncertainty.json").read_text())[1]["dataset_version"]


def test_frames_to_reach():
    hist = [{"labeled_frames": 100, "ap": 0.2}, {"labeled_frames": 200, "ap": 0.6}]
    assert frames_to_reach(hist, 0.4) == pytest.approx(150)
    assert frames_to_reach(hist, 0.9) is None
