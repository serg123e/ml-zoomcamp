"""Deploy the prediction service to Modal (serverless, scales to zero).

    uvx modal setup                  # once: log in to Modal
    uvx modal deploy modal_app.py    # prints the public URL

The same FastAPI app as in predict.py and the same locked dependencies as in uv.lock.
When idle, the container is stopped; the next request waits for a cold start
(a few seconds) instead of failing.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version='3.11')
    .uv_sync(str(ROOT), extra_options='--no-dev', uv_version='0.10.11')
    .add_local_python_source('predict', 'features')
    .add_local_file(ROOT / 'model.bin', '/root/model.bin')  # predict.py looks next to itself
)

app = modal.App('corovans-death')


@app.function(image=image, cpu=1.0, memory=512, scaledown_window=300)
@modal.asgi_app(label='corovans-death')
def web():
    from predict import app as fastapi_app

    return fastapi_app
