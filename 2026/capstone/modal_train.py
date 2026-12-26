"""Train the detector on a Modal GPU (train.py inside), one run per call; the result comes back to runs/<name>/.

    uv run python prepare_data.py                     # the COCO tiles in data/coco
    uvx modal run modal_train.py --name small-lr1e-4 --size Small --lr 1e-4
    uvx modal run modal_train.py::sweep               # all runs of the notebook, in parallel

The tiles are uploaded with the image; checkpoints and the ONNX model are kept in the Modal volume «facade-runs»
and copied to runs/<name>/ (the big .pth checkpoints stay in the volume).
"""
from pathlib import Path

import modal

ROOT = Path(__file__).parent
GPU = "L40S"

image = (
    modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
    .apt_install("libgl1", "libglib2.0-0", "gcc")          # gcc: Triton builds its kernels on the GPU
    .pip_install_from_requirements(str(ROOT / "requirements-train.txt"),
                                   extra_index_url="https://download.pytorch.org/whl/cu124")
    .add_local_file(ROOT / "train.py", "/root/train.py")
    .add_local_dir(ROOT / "data" / "coco", "/root/coco")
)
volume = modal.Volume.from_name("facade-runs", create_if_missing=True)
app = modal.App("facade-train", image=image)

RUNS = [  # name, size, lr: model sizes at the default learning rate, then the learning rate of Small
    ("nano-lr1e-4", "Nano", 1e-4),
    ("small-lr1e-4", "Small", 1e-4),
    ("medium-lr1e-4", "Medium", 1e-4),
    ("small-lr5e-5", "Small", 5e-5),
    ("small-lr2e-4", "Small", 2e-4),
]
KEEP = ("model.onnx", "metrics.csv", "args.json", "training_config.json", "train.txt")


@app.function(gpu=GPU, volumes={"/runs": volume}, timeout=3 * 3600)
def train(name: str, size: str, lr: float) -> dict[str, bytes]:
    import subprocess

    out = f"/runs/{name}"
    with open("/tmp/train.txt", "w") as log:
        subprocess.run(["python", "/root/train.py", "--data", "/root/coco", "--out", out, "--size", size, "--lr", str(lr)],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    Path(f"{out}/train.txt").write_bytes(Path("/tmp/train.txt").read_bytes())
    volume.commit()
    return {f: Path(out, f).read_bytes() for f in KEEP if Path(out, f).exists()}


def save(name: str, files: dict[str, bytes]):
    d = ROOT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    for f, data in files.items():
        (d / f).write_bytes(data)
    print("saved", d, sorted(files))


@app.local_entrypoint()
def main(name: str, size: str = "Small", lr: float = 1e-4):
    save(name, train.remote(name, size, lr))


@app.local_entrypoint()
def sweep():
    for (name, _, _), files in zip(RUNS, train.starmap(RUNS)):
        save(name, files)
