"""Web service: a rectified facade photo in, the boxes and the facade grammar out.

    uv run uvicorn predict:app --port 9696
    curl -F image=@data/facades/test/02_5280_5.png http://localhost:9696/predict

Form fields: image (PNG or JPEG of a rectified facade, black outside the photo), px_per_m (default 20),
threshold (default: the one chosen in the notebook, saved in model.json next to the model).
"""
from __future__ import annotations

import io
import json
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from facades import PX_PER_M, Detector, describe, grammar

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_PATH", os.path.join(HERE, "model.onnx"))
META = json.load(open(os.path.join(HERE, "model.json"))) if os.path.exists(os.path.join(HERE, "model.json")) else {}
MAX_SIDE = 6000   # 300 m at 20 px/m: longer pictures are not one facade

detector = Detector(MODEL, threshold=META.get("threshold", 0.4))
app = FastAPI(title="Facade grammar")


@app.get("/health")
def health():
    return {"status": "ok", "model": META.get("name", os.path.basename(MODEL))}


@app.post("/predict")
async def predict(image: UploadFile = File(...), px_per_m: float = Form(PX_PER_M), threshold: float | None = Form(None)):
    try:
        im = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "not an image")
    if max(im.size) > MAX_SIDE:
        raise HTTPException(400, f"picture is larger than {MAX_SIDE} px")
    if px_per_m != PX_PER_M:   # the model was trained at 20 px/m: bring the picture to that scale
        k = PX_PER_M / px_per_m
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.BILINEAR)
    boxes = detector.detect(im, threshold)
    g = grammar(boxes, im, PX_PER_M)
    counts: dict[str, int] = {}
    for b in boxes:
        counts[b["c"]] = counts.get(b["c"], 0) + 1
    return {"summary": describe(g), "counts": counts, "grammar": g, "boxes": boxes, "px_per_m": PX_PER_M}
