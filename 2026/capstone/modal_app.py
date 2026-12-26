"""Deploy the facade service to Modal (serverless CPU, scales to zero).

    uvx modal setup                  # once: log in to Modal
    uvx modal deploy modal_app.py    # prints the public URL

The same FastAPI app as predict.py with the same locked dependencies (uv.lock). When idle the container stops;
the first request after that waits for a cold start (~10 s: the model is 110 MB).
"""
from pathlib import Path

import modal

ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync(str(ROOT), extra_options="--no-dev", uv_version="0.10.11")
    .add_local_python_source("predict", "facades")
    .add_local_file(ROOT / "model.onnx", "/root/model.onnx")   # predict.py looks next to itself
    .add_local_file(ROOT / "model.json", "/root/model.json")
)

app = modal.App("facade-grammar")


@app.function(image=image, cpu=2.0, memory=2048, scaledown_window=300)
@modal.asgi_app(label="facade-grammar")
def web():
    from predict import app as fastapi_app

    return fastapi_app
