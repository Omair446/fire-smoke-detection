#!/usr/bin/env python3
"""
Train a YOLO fire & smoke detector with Ultralytics (YOLO26 by default, YOLO11 also works).

Typical runs:
    # Full-quality run on a GPU (Kaggle / Colab / PC with NVIDIA card)
    python scripts/train.py --data datasets/dfire/dfire.yaml --model yolo26s.pt --epochs 100 --imgsz 640

    # Quick run on a CPU or weak GPU: random 6000-image sample, smaller images
    python scripts/train.py --data datasets/dfire/dfire.yaml --subset 6000 --epochs 4 --imgsz 416 --device cpu

The best checkpoint is copied to weights/ when training ends.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a YOLO fire & smoke detector")
    p.add_argument("--data", default="datasets/dfire/dfire.yaml", help="dataset YAML")
    p.add_argument("--model", default="yolo26n.pt",
                   help="starting weights: yolo26n/s/m/l/x.pt or yolo11n/s/m.pt (bigger = more accurate, slower)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="-1 picks the largest batch that fits the GPU")
    p.add_argument("--device", default=None, help="'0', '0,1' or 'cpu' (default: auto)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cache", default="false", choices=["false", "ram", "disk"],
                   help="cache decoded images: 'ram' is fastest if the dataset fits in memory")
    p.add_argument("--patience", type=int, default=30, help="stop early after this many epochs without gain")
    p.add_argument("--subset", type=int, default=0, help="train on a random, class-balanced N-image sample")
    p.add_argument("--close-mosaic", type=int, default=10, help="turn mosaic off for the last N epochs")
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--project", default=str(ROOT / "runs" / "train"))
    p.add_argument("--name", default="fire_smoke")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None, help="path to runs/.../weights/last.pt to continue a stopped run")
    p.add_argument("--out", default=None, help="where to copy the best weights (default: weights/fire_smoke_<model>.pt)")
    return p.parse_args()


def make_subset(data_yaml: Path, n: int, seed: int) -> Path:
    """Write a list of N random train images (same mix of fire/smoke/both/none as the full set)."""
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg.get("path", data_yaml.parent))
    img_dir = root / cfg["train"]
    groups: dict[str, list[Path]] = defaultdict(list)
    sa, sb = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
    for img in sorted(img_dir.glob("*.jpg")):
        lbl = Path(sb.join(str(img).rsplit(sa, 1))).with_suffix(".txt")  # same rule as Ultralytics
        classes = {ln.split()[0] for ln in lbl.read_text().splitlines() if ln.strip()} if lbl.exists() else set()
        groups["".join(sorted(classes)) or "none"].append(img)
    total = sum(len(v) for v in groups.values())
    rng = random.Random(seed)
    chosen: list[Path] = []
    for key, files in groups.items():
        k = round(n * len(files) / total)
        chosen += rng.sample(files, min(k, len(files)))
        print(f"  subset group {key!r}: {min(k, len(files))} of {len(files)}")
    rng.shuffle(chosen)
    list_file = root / f"train_subset_{n}.txt"
    list_file.write_text("\n".join(str(p) for p in chosen) + "\n")
    cfg["train"] = str(list_file)
    cfg["path"] = str(root)
    out_yaml = root / f"{data_yaml.stem}_subset_{n}.yaml"
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"  wrote {len(chosen)} images to {list_file}")
    return out_yaml


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    if args.resume:
        YOLO(args.resume).train(resume=True)
        return

    data = Path(args.data).resolve()
    if args.subset:
        data = make_subset(data, args.subset, args.seed)

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        cache=False if args.cache == "false" else args.cache,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        close_mosaic=args.close_mosaic,
        warmup_epochs=args.warmup_epochs,
        cos_lr=True,
        # Augmentation tuned for fire & smoke:
        hsv_h=0.010,   # small hue shift: fire colour is a real cue, never make blue "fire"
        hsv_s=0.6,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,    # smoke rises; upside-down scenes are unrealistic
        mosaic=1.0,
        plots=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    out = Path(args.out) if args.out else ROOT / "weights" / f"fire_smoke_{Path(args.model).stem}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    metrics = getattr(model.trainer, "metrics", {}) or {}
    summary = {"weights": str(out), "run_dir": str(save_dir), "data": str(data),
               "model": args.model, "epochs": args.epochs, "imgsz": args.imgsz,
               "val_metrics": {k: round(float(v), 4) for k, v in metrics.items()}}
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
