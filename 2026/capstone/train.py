"""Train the facade detector (RF-DETR, Apache 2.0) on the COCO tiles of prepare_data.py and export it to ONNX.

Needs a CUDA GPU and the training dependencies (requirements-train.txt). The runs of the notebook were made on Modal
with modal_train.py, which calls this script. On a laptop without a GPU, --smoke checks that the whole chain works
(8 tiles, 1 epoch, CPU) in a few minutes.

    python train.py --size Small --lr 1e-4 --out runs/small-lr1e-4
    python train.py --smoke --out runs/smoke
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "coco")


def smoke_subset(src: str, dst: str, n: int = 8) -> str:
    """a copy of the COCO folder with only the first n tiles of each split"""
    shutil.rmtree(dst, ignore_errors=True)
    for split in ("train", "valid", "test"):
        os.makedirs(f"{dst}/{split}")
        c = json.load(open(f"{src}/{split}/_annotations.coco.json"))
        keep = c["images"][:n]
        ids = {im["id"] for im in keep}
        for im in keep:
            shutil.copy(f"{src}/{split}/{im['file_name']}", f"{dst}/{split}/")
        c["images"] = keep
        c["annotations"] = [a for a in c["annotations"] if a["image_id"] in ids]
        json.dump(c, open(f"{dst}/{split}/_annotations.coco.json", "w"))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="Small", choices=["Nano", "Small", "Medium"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=20, help="stop when validation mAP has not improved for this many epochs")
    ap.add_argument("--smoke", action="store_true", help="8 tiles, 1 epoch, batch 2, on CPU")
    args = ap.parse_args()

    import rfdetr

    data, device = args.data, None
    if args.smoke:
        data = smoke_subset(args.data, os.path.join(args.out, "coco-smoke"))
        args.epochs, args.batch, device = 1, 2, "cpu"
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    cls = getattr(rfdetr, f"RFDETR{args.size}")
    model = cls(**({"device": device} if device else {}))
    model.train(dataset_dir=data, output_dir=args.out, epochs=args.epochs, batch_size=args.batch, grad_accum_steps=1,
                lr=args.lr, early_stopping=True, early_stopping_patience=args.patience, tensorboard=False,
                num_workers=0 if args.smoke else 8, **({"device": device} if device else {}))

    # export the best checkpoint (by validation mAP), not the weights of the last epoch
    best = os.path.join(args.out, "checkpoint_best_total.pth")
    if os.path.exists(best):
        model = cls(pretrain_weights=best, **({"device": device} if device else {}))
    model.export(output_dir=args.out, verbose=False)
    onnx = sorted(glob.glob(os.path.join(args.out, "*.onnx")))
    if onnx and not onnx[0].endswith("model.onnx"):
        os.replace(onnx[0], os.path.join(args.out, "model.onnx"))
    print("model:", os.path.join(args.out, "model.onnx"))


if __name__ == "__main__":
    main()
