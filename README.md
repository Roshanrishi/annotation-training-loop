# Annotation-to-Training Data Loop

A closed loop that decides which LiDAR frames to label next, sends them for
annotation (CVAT, or a simulated annotator), quality-checks the returned
labels, publishes a versioned dataset, retrains a BEV object detector and
repeats. Every model run links to the exact dataset version it was trained
on.

```mermaid
flowchart LR
    P[(unlabelled pool)] --> S{select<br/>uncertainty or random}
    S --> A[annotate<br/>CVAT task / simulated]
    A --> Q{label QA}
    Q -->|rejected frames dropped| A
    Q --> D[(dataset@content-hash<br/>+ DVC)]
    D --> T[train BEV CenterNet<br/>MLflow run tagged with version]
    T --> E[evaluate AP on held-out set]
    T -->|heatmaps on pool| S
```

## Components

| Module | What it does |
|---|---|
| `data.py` | Synthetic LiDAR frames (vehicles, pedestrians, equipment, plus clutter that gets sparser with range) and a 3-channel BEV raster at 0.4 m: occupancy, max height and density |
| `cvat.py` | CVAT REST client: renders BEV PNGs, creates tasks, uploads images, pulls rectangles and converts pixels back to metres |
| `validate_labels.py` | Label QA: unknown classes, out-of-range boxes, degenerate or implausible sizes, duplicate boxes (IoU > 0.7), frames missing from the export, empty frames (warning). Bad frames are dropped before training |
| `dataset.py` | Publishes `name@<sha256 of tensors+labels>` with a manifest and parent version. Identical data always gets the same version. Runs `dvc add` when inside a DVC repo |
| `model.py` | CenterNet-style BEV detector: class heatmaps plus box-size regression, focal loss, 3x3 max-pool peak decoding |
| `train.py` | Training with AdamW, one-cycle LR and flip augmentation. AP, precision and recall come from centre-distance matching. Runs are logged to MLflow with the dataset version as a tag |
| `select.py` | Uncertainty sampling: sum of binary entropy over heatmap peaks, so frames full of borderline detections are labelled first. Random sampling is the baseline |
| `loop.py` | Orchestrates the loop. `simulate` runs one strategy and `compare` runs both on the same budget |

## Results

Setup: a 2,000-frame pool, a 300-frame held-out test set, a 100-frame random
cold start, then 100 frames per round with 12 epochs on CPU. The simulated
annotator adds 0.1 m jitter and corrupts about 4% of frames.

| Round | Random: labelled frames | Random: AP | Uncertainty: labelled frames | Uncertainty: AP |
|---|---|---|---|---|
| 0 (shared cold start) | 97 | 0.800 | 97 | 0.800 |
| 1 | 190 | 0.957 | 190 | 0.960 |
| 2 | 288 | 0.974 | 288 | 0.974 |
| 3 | 382 | 0.979 | 383 | 0.984 |
| 4 | 478 | 0.983 | 480 | **0.990** |

Uncertainty sampling reached random sampling's final AP (0.983) with about
**373 labelled frames instead of 478, 22% fewer labels**. That figure is
interpolated between rounds. This is a single seed on synthetic data, so
treat it as indicative. Re-run `labelloop compare` with other seeds before
relying on the exact number.

The label QA gate rejected 22 corrupted frames (random run) and 20
(uncertainty run) before they reached training.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,mlflow]"
pytest -q

labelloop compare --pool 2000 --init 100 --budget 100 --iterations 5
mlflow ui                      # browse runs; each is tagged with its dataset_version
```

With real annotators, start CVAT
([docker compose setup](https://docs.cvat.ai/docs/administration/basics/installation/)),
then:

```bash
export CVAT_TOKEN=...          # CVAT > profile > access token
labelloop simulate --annotator cvat --cvat-url http://localhost:8080
```

Each iteration creates a CVAT task of BEV renders, waits for it to be marked
completed, pulls the rectangles and runs them through the same QA gate.
