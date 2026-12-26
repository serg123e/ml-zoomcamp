"""Download the facade dataset and cut it into COCO tiles for training.

    uv run python prepare_data.py            # -> data/facades/ (pictures and boxes), data/coco/ (train/valid/test tiles)
    uv run python prepare_data.py --models   # also the five trained models -> runs/<run>/model.onnx, and the
                                             # final one (named in model.json) -> model.onnx

data/facades/pool/  434 views of 378 walls with SAM 3 draft boxes (the training labels)
data/facades/test/  31 facades of other walls; 18 of them checked by hand ("checked": true), the test set
A tile goes to train or valid by a hash of its wall id, so all views of a wall stay in one split.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
import zlib

import numpy as np
from PIL import Image

from facades import CLASSES, TILE, tiles

RELEASE = "https://github.com/serg123e/ml-zoomcamp/releases/download/capstone-facades-v1"
SHA256 = "c84f484101d0d19f468adc8a930401c67488353b5d4a2b1db787568382c13bae"
MODELS = {   # the runs of modal_train.py, exported to ONNX
    "nano-lr1e-4": "b81fa6fc6da5288399cd84aecf693263a325e935a444141afe612267292e9cfc",
    "small-lr1e-4": "6b35a02ca1c98babdc664cf9286d695968d2a9fdf20ee1bcd219228574ffc16a",
    "medium-lr1e-4": "84bce559eafaa66f878e9c8ac82d12c78ca29c32584362ee58cab6f6c29ef65e",
    "small-lr5e-5": "1f94bd952355a3a94e86eb3e3b5e11ca27819ebdb9535fa520f032e1ab65d89b",
    "small-lr2e-4": "bebbeee99036753dbe4a625210f351ef9b904695a3231c39312473a04f314a05",
}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MIN_PHOTO = 0.35   # a tile that is mostly black (outside the photo) teaches nothing


def fetch(url: str, path: str, sha256: str):
    """download url to path unless it is there already, and check its checksum"""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", url)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise SystemExit(f"checksum mismatch for {path}: {h.hexdigest()}")


def download_models():
    for run, sha in MODELS.items():
        fetch(f"{RELEASE}/{run}.onnx", os.path.join(HERE, "runs", run, "model.onnx"), sha)
    final = json.load(open(os.path.join(HERE, "model.json")))["name"]
    shutil.copy(os.path.join(HERE, "runs", final, "model.onnx"), os.path.join(HERE, "model.onnx"))
    print("model.onnx =", final)


def download():
    archive = os.path.join(DATA, "facades-v1.tar.gz")
    fetch(f"{RELEASE}/facades-v1.tar.gz", archive, SHA256)
    if not os.path.isdir(os.path.join(DATA, "facades")):
        with tarfile.open(archive) as t:
            t.extractall(DATA, filter="data")


def facade_ids(folder: str) -> list[str]:
    """<id>.json files with boxes (not <id>.draft.json and not walls.json)"""
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{folder}/*.json")
                  if os.path.basename(p).count(".") == 1 and not p.endswith("walls.json"))


def wall_of(facade_id: str) -> str:
    """<row>_<edge> of a pool view (<row>_<edge> or <row>_<edge>_<walk time>)"""
    return "_".join(facade_id.split("_")[:2])


def split_of(facade_id: str) -> str:
    return "valid" if zlib.crc32(wall_of(facade_id).encode()) % 10 == 0 else "train"


def add(coco: dict, split: str, folder: str, i: str, out: str):
    im = Image.open(f"{folder}/{i}.png").convert("RGB")
    boxes = json.load(open(f"{folder}/{i}.json"))["boxes"]
    a = np.asarray(im)
    for x0, y0 in tiles(*im.size):
        t = a[y0:y0 + TILE, x0:x0 + TILE]
        if (t.sum(2) > 30).mean() < MIN_PHOTO:
            continue
        canvas = np.zeros((TILE, TILE, 3), np.uint8)   # small facades: black around them, as outside the photo
        canvas[:t.shape[0], :t.shape[1]] = t
        name = f"{i}_{x0}_{y0}.jpg"
        Image.fromarray(canvas).save(f"{out}/{split}/{name}", quality=92)
        img_id = len(coco[split]["images"])
        coco[split]["images"].append({"id": img_id, "file_name": name, "width": TILE, "height": TILE})
        for r in boxes:
            bx0, by0, bx1, by1 = r["b"]
            cx0, cy0, cx1, cy1 = max(bx0, x0), max(by0, y0), min(bx1, x0 + TILE), min(by1, y0 + TILE)
            if cx1 - cx0 < 4 or cy1 - cy0 < 4:
                continue
            if (cx1 - cx0) * (cy1 - cy0) < 0.5 * (bx1 - bx0) * (by1 - by0):
                continue   # less than half of the box is in this tile: a neighbouring tile has it
            coco[split]["annotations"].append({
                "id": len(coco[split]["annotations"]), "image_id": img_id, "category_id": CLASSES.index(r["c"]),
                "bbox": [round(cx0 - x0, 1), round(cy0 - y0, 1), round(cx1 - cx0, 1), round(cy1 - cy0, 1)],
                "area": round((cx1 - cx0) * (cy1 - cy0), 1), "iscrowd": 0})


def build_coco(out: str):
    shutil.rmtree(out, ignore_errors=True)
    cats = [{"id": k, "name": c, "supercategory": c} for k, c in enumerate(CLASSES)]
    coco = {s: {"images": [], "annotations": [], "categories": cats} for s in ("train", "valid", "test")}
    for s in coco:
        os.makedirs(f"{out}/{s}")
    pool, test = os.path.join(DATA, "facades/pool"), os.path.join(DATA, "facades/test")
    for i in facade_ids(pool):
        add(coco, split_of(i), pool, i, out)
    for i in facade_ids(test):
        add(coco, "test", test, i, out)
    for s, c in coco.items():
        json.dump(c, open(f"{out}/{s}/_annotations.coco.json", "w"))
        print(f"{s:5} {len(c['images']):4} tiles {len(c['annotations']):6} boxes")


if __name__ == "__main__":
    import sys

    download()
    build_coco(os.path.join(DATA, "coco"))
    if "--models" in sys.argv:
        download_models()
