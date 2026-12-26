# Facade grammar: windows, doors and balconies on facade photos

ML Zoomcamp 2026 capstone 1. The photos are my own, taken on walks through Lloret de Mar (Spain) for
**[Lloret 3D](https://lloret3d.es/)**, the open 3D map of the town that I build.

![A test facade and the boxes the model finds on it](images/13_5090_0.jpg)

## Problem

Lloret 3D builds every house from open data: building outlines from the cadastre, heights from lidar, streets from
OpenStreetMap. None of these sources says what a facade looks like. So the map draws a facade from a **facade
grammar**: a short description in metres, bottom-up. It holds the ground floor with its doors and shops, then the
upper floors with their height, the rhythm of windows (bays) and the kind of balconies. Without a photo the grammar
is guessed from the building's age and use, so most houses look alike.

A phone app takes photos of the walls during a walk and **rectifies** them: the perspective is removed, so a wall
is a flat picture at a fixed scale of **20 px per metre**. This project is the step after that:

```
rectified photo ──► detector (RF-DETR, ONNX) ──► boxes: window, door, balcony, shop, shutter, awning, sign, fence, roof
                                                   └─► rule ──► grammar: ground floor, floors × height, bay rhythm, balconies
```

- **Detector:** object detection with 9 facade classes, plus `ignore` for what hides the wall (trees, cars,
  people).
- **Grammar:** a deterministic rule on the boxes (`facades.grammar`). The windows of a floor share their top edge
  (the lintel), so the tops are grouped into floors. Boxes of one opening are grouped into bays.
- **Constraint:** the model must run where the map is built and later on the phone, so it is exported to ONNX and
  runs on a CPU.

Example answer of the service for the facade above:

```
25 x 22 m; ground floor 5.8 m: 4 awning, 1 door; 5 upper floors x 2.9 m; bay 3.0 m; balconies: strip
```

## Data

Download: [GitHub release `capstone-facades-v1`](https://github.com/serg123e/ml-zoomcamp/releases/tag/capstone-facades-v1)
(75 MB, checksum checked by `prepare_data.py`).

| Part | What | Labels |
|---|---|---|
| `pool/` | 434 views of 378 walls (some walls were photographed on several walks) | drafts by **SAM 3**, an open segmentation model too big for a phone |
| `test/` | 31 facades of *other* walls | SAM 3 drafts; **18 checked and corrected by hand** (`"checked": true`) |

- Every facade is `<id>.png` plus `<id>.json` with boxes `{"c": class, "b": [x0, y0, x1, y1] in px, "p": confidence}`.
  The test facades also keep the draft they started from (`<id>.draft.json`).
- **Splits are by wall:** a wall's views are all in train or all in validation (a hash of the wall id; 400 / 34
  views). The test walls are never seen in training. Only the 18 hand-checked facades are used to measure models.
- `prepare_data.py` cuts the facades into **512 px tiles** (25.6 m), half-overlapping, the way the phone will cut
  them: 512 train, 39 validation and 63 test tiles in COCO format.

## Approach

Everything is in [`notebook.ipynb`](notebook.ipynb):

1. **EDA:** facade sizes (median 12 × 17 m), class balance (windows are 42 % of the boxes, shops and shutters
   1–2 %), box sizes in metres (a median window is 1.15 × 1.05 m, only 23 × 21 px), SAM 3 confidence per class,
   drafts against hand-checked boxes on an example.
2. **Label quality:** the drafts reach F1 0.90 against the hand-checked boxes. That is optimistic, because 8 of the
   18 facades needed no fix. Doors and shop windows are their weak spot (precision 0.2–0.3).
3. **Model selection:** RF-DETR (Apache 2.0, DINOv2 backbone, pretrained on COCO) in three sizes (Nano, Small,
   Medium), then the learning rate of Small (5e-5, 1e-4, 2e-4). Early stopping on validation mAP; trained on Modal
   GPUs (`modal_train.py`).
4. **Test:** every model on the 18 hand-checked facades, run exactly like the service runs it. A found box is right
   when it overlaps a hand-checked box of the same class with IoU ≥ 0.5.
5. **Threshold:** the run and the confidence threshold are chosen on the validation walls, not on the test.
6. **Grammar:** the grammar built from the model's boxes is compared with the grammar built from the hand-checked
   boxes.

## Results

On the 18 hand-checked test facades:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| RF-DETR Nano, lr 1e-4 | 0.762 | 0.598 | 0.670 |
| RF-DETR Small, lr 1e-4 | 0.764 | 0.651 | 0.703 |
| **RF-DETR Medium, lr 1e-4** (chosen on validation) | 0.752 | 0.661 | 0.703 |
| RF-DETR Small, lr 5e-5 | 0.763 | 0.639 | 0.695 |
| RF-DETR Small, lr 2e-4 | 0.772 | 0.651 | 0.706 |
| SAM 3 drafts (the teacher, optimistic) | 0.887 | 0.921 | 0.904 |

All rows use threshold 0.4. Every size takes 1–3 s per facade on my laptop CPU (the number changes from run to
run): they share the same DINOv2 backbone, so the ONNX files are all 100–115 MB.

- **Final model:** Medium at threshold **0.5**, both chosen on validation: precision 0.79, recall 0.62,
  **F1 0.70** on the test. On the test, F1 hardly changes between thresholds 0.35 and 0.5 (0.698–0.703).
- **Size matters only at the low end.** Nano is behind; Small and Medium are equal on the test. The differences
  of ±0.01 are below the noise of 18 facades. Learning rates 1e-4 and 2e-4 end equal, and 5e-5 is too slow.
- **The student misses what the teacher finds.** Precision drops a little (0.79 against 0.89 of SAM 3), recall a
  lot (0.62 against 0.92): the model misses boxes that SAM 3 finds. Windows and balconies, which the grammar needs most, are the best
  classes (F1 0.72 / 0.75). Doors, shops and shutters are weak and have only 2–11 true boxes each in the test.
- **The grammar is more robust than the boxes.** Floor height and bay rhythm have a median error of **0.04 m**
  against the grammar from hand-checked boxes, within 0.5 m on 14–15 of 18 facades. The number of floors is exact
  on 10 of 18 and within one floor on 14. When the model misses all windows of a floor, two floors merge.
- **Next step:** more hand-checked walls. The labels are drafts, which caps the model below its teacher, and a
  bigger model did not help.

## Project structure

| File | What it does |
|---|---|
| `prepare_data.py` | downloads the dataset (and with `--models` the five trained models), cuts COCO tiles |
| `facades.py` | shared code: tiles, the ONNX detector, scoring, the upper-floor rule, the grammar |
| `notebook.ipynb` | EDA, label quality, model selection, threshold, grammar evaluation |
| `train.py` | trains one RF-DETR model on the tiles and exports it to ONNX (`--smoke`: a 2-minute CPU check) |
| `modal_train.py`, `requirements-train.txt` | runs `train.py` on a Modal GPU; `::sweep` runs all five runs of the notebook |
| `runs/<run>/` | training logs of the five runs (`metrics.csv`, `args.json`, `train.txt`); their ONNX models are in the release |
| `model.json` | the final run and threshold, read by `predict.py` |
| `predict.py` | FastAPI web service |
| `test_predict.py`, `sample_facade.png` | sends a test facade to the service and checks the answer |
| `Dockerfile`, `pyproject.toml`, `uv.lock`, `.python-version` | environment and container |
| `modal_app.py` | deploys the service to the cloud (Modal) |

## How to run

You need [uv](https://docs.astral.sh/uv/) 0.10+ and, for the container, Docker.

```bash
git clone https://github.com/serg123e/ml-zoomcamp.git
cd ml-zoomcamp/2026/capstone
uv sync                                   # .venv with the locked dependencies (Python 3.11)
source .venv/bin/activate                 # optional: then `python ...` works without `uv run`
uv run python prepare_data.py --models    # dataset (75 MB) + the five trained models (560 MB) + model.onnx
```

**Notebook:** `uv run jupyter notebook notebook.ipynb`. A full run takes about 8 minutes on a CPU; it uses the
downloaded models, so no GPU is needed.

**Train.** RF-DETR needs a CUDA GPU. To retrain every model of the notebook on Modal (one L40S per run, 7–11
minutes each):

```bash
uvx modal setup                                   # once: log in to Modal
uvx modal run modal_train.py::sweep               # -> runs/<run>/model.onnx, metrics.csv, ...
uvx modal run modal_train.py::main --name small-lr1e-4 --size Small --lr 1e-4   # one run
```

On your own GPU machine:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-train.txt
python train.py --size Medium --lr 1e-4 --out runs/medium-lr1e-4
```

Without a GPU, `python train.py --smoke --out runs/smoke` runs the whole chain (8 tiles, 1 epoch, ONNX export) on
the CPU in about 2 minutes. It needs the same `requirements-train.txt`, CPU wheels are fine.

**Serve locally:**

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
uv run python test_predict.py             # in another terminal
```

**Docker** (after `prepare_data.py --models`, which puts `model.onnx` next to the Dockerfile):

```bash
docker build -t facade-grammar .
docker run -it --rm -p 9696:9696 facade-grammar
uv run python test_predict.py
```

## API

`POST /predict` takes a rectified facade as a file upload (`image`, PNG or JPEG, black outside the photo). Optional
form fields: `px_per_m` (default 20; other scales are resized to 20) and `threshold` (default from `model.json`).

```bash
curl -F image=@sample_facade.png http://localhost:9696/predict
```

```json
{
  "summary": "25 x 22 m; ground floor 5.8 m: 4 awning, 1 door; 5 upper floors x 2.9 m; bay 3.0 m; balconies: strip",
  "counts": {"window": 39, "balcony": 13, "awning": 19, "door": 1, "sign": 1, "ignore": 6},
  "grammar": {"width_m": 24.8, "height_m": 22.2, "split": "z", "items": [
    {"t": "base", "h": 5.76, "items": [{"t": "awning", "u": [0.9, 6.42]}, "..."]},
    {"t": "body", "h": "*", "floor_h": 2.89, "items": [
      {"t": "floor", "n": 1, "lintel_z": 8.25, "bays": 6, "bay_m": 2.98, "window_m": [1.1, 0.94], "balcony": "strip"},
      "..."]}]},
  "boxes": [{"c": "sign", "b": [113.5, 286.0, 184.4, 303.9], "p": 0.925}, "..."],
  "px_per_m": 20
}
```

In the grammar, `u` is the span along the wall in metres from its left edge, `lintel_z` the height of the
window tops above the lowest row of the photo, `bay_m` the step between openings, and `window_m` the median
width × height of the windows of the floor. A file that is not an image gets HTTP 400. `GET /health` is a liveness
check, and the interactive docs are at http://localhost:9696/docs.

## Cloud deployment

The service runs on [Modal](https://modal.com) (serverless, CPU):
**https://serg123e--facade-grammar.us-east.modal.run**

```bash
uv run python test_predict.py https://serg123e--facade-grammar.us-east.modal.run
curl -F image=@sample_facade.png https://serg123e--facade-grammar.us-east.modal.run/predict
```

The container stops when idle. The first request after that waits for a cold start, about 7 s with the model.
To deploy your own copy:

```bash
uvx modal setup
uvx modal deploy modal_app.py             # prints the URL
```

## Limitations

- The test has 18 facades: about 1300 boxes, but only 2–11 of the rarer classes.
- Training labels are SAM 3 drafts, and the hand-checked test facades are corrected drafts, not labels drawn
  from scratch. Both favour SAM 3 in the comparison.
- Heights in the grammar are measured from the lowest row of the photo. Where the photo shows the pavement or
  parked cars below the facade, the ground floor comes out taller.
- The rule that turns doors and shop windows above 4.5 m into windows misses a door on the first upper floor
  over a tall ground floor (the red box on the right of the picture above).
