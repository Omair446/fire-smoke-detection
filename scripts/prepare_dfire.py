#!/usr/bin/env python3
"""
Download the D-Fire fire & smoke dataset and convert it to Ultralytics YOLO format.

D-Fire (Venancio et al., 2022) has 21,527 images with YOLO boxes for two classes:
    0 = smoke, 1 = fire
About 9,800 images contain neither, which teaches the model what is NOT fire
(sunsets, red lights, fog, clouds) and keeps false alarms down.

Original source (CC0-1.0): https://github.com/gaia-solutions-on-demand/DFireDataset
This script downloads a Parquet mirror from the Hugging Face Hub (badsaarow/d-fire)
because it needs no login, so it works the same on Colab, Kaggle and servers.

Output:
    <out>/images/{train,val,test}/*.jpg
    <out>/labels/{train,val,test}/*.txt
    <out>/dfire.yaml          <- pass this to train.py / evaluate.py
    <out>/stats.json

Examples:
    python scripts/prepare_dfire.py --out datasets/dfire
    python scripts/prepare_dfire.py --out datasets/dfire --max-side 640      # smaller, faster training
    python scripts/prepare_dfire.py --out datasets/dfire --parquet-dir data_raw  # shards already downloaded
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

CLASS_NAMES = {0: "smoke", 1: "fire"}
HF_REPO = "badsaarow/d-fire"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare the D-Fire dataset in YOLO format")
    p.add_argument("--out", default="datasets/dfire", help="output folder")
    p.add_argument("--parquet-dir", default=None,
                   help="folder with already-downloaded *.parquet shards (skips download)")
    p.add_argument("--hf-repo", default=HF_REPO, help="Hugging Face dataset repo to download")
    p.add_argument("--val-fraction", type=float, default=0.10,
                   help="share of the official train split held out for validation")
    p.add_argument("--max-side", type=int, default=0,
                   help="resize so the longest side is at most this many pixels (0 = keep originals)")
    p.add_argument("--workers", type=int, default=2, help="processes used for resizing")
    return p.parse_args()


def download_shards(repo_id: str, cache_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo_id} from the Hugging Face Hub (about 3.1 GB)...")
    local = snapshot_download(repo_id=repo_id, repo_type="dataset",
                              allow_patterns=["data/*.parquet"], local_dir=str(cache_dir))
    return Path(local) / "data"


def clean_label(text: str | None) -> list[str]:
    """Parse YOLO label text, clip boxes into the image and drop broken or tiny ones."""
    out = []
    for line in (text or "").strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            c = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if c not in CLASS_NAMES:
            continue
        x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
        x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
        w, h = x2 - x1, y2 - y1
        if w < 0.002 or h < 0.002:
            continue
        out.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}")
    return out


def is_val(filename: str, fraction: float) -> bool:
    """Deterministic split, so every run (and every machine) gets the same val set."""
    h = int(hashlib.md5(filename.encode()).hexdigest()[:8], 16)
    return (h % 10_000) < fraction * 10_000


def write_image(args: tuple[bytes, str, int]) -> tuple[int, int]:
    data, dst, max_side = args
    if max_side <= 0:
        Path(dst).write_bytes(data)
        return 0, 0
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return -1, -1
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    else:
        Path(dst).write_bytes(data)
    return img.shape[:2]


def main() -> None:
    args = parse_args()
    out = Path(args.out).resolve()
    shard_dir = Path(args.parquet_dir) if args.parquet_dir else download_shards(args.hf_repo, out / "_parquet")
    shards = sorted(shard_dir.glob("*.parquet"))
    if not shards:
        sys.exit(f"No .parquet files found in {shard_dir}")

    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = Counter()
    boxes = {s: Counter() for s in ("train", "val", "test")}
    kinds = {s: Counter() for s in ("train", "val", "test")}
    bad = 0

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for shard in shards:
            official = "test" if shard.name.startswith("test") else "train"
            pf = pq.ParquetFile(shard)
            print(f"  {shard.name}: {pf.metadata.num_rows} images")
            for rg in range(pf.metadata.num_row_groups):
                table = pf.read_row_group(rg, columns=["image", "label", "filename"]).to_pylist()
                jobs = []
                for row in table:
                    name = Path(row["filename"]).name
                    split = official if official == "test" else ("val" if is_val(name, args.val_fraction) else "train")
                    lines = clean_label(row["label"])
                    stem = Path(name).stem
                    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    jobs.append((row["image"]["bytes"], str(out / "images" / split / f"{stem}.jpg"), args.max_side))
                    classes = {int(l.split()[0]) for l in lines}
                    for l in lines:
                        boxes[split][CLASS_NAMES[int(l.split()[0])]] += 1
                    kinds[split]["none" if not classes else "fire+smoke" if len(classes) == 2
                                 else CLASS_NAMES[classes.pop()] + " only"] += 1
                    images[split] += 1
                for res in pool.map(write_image, jobs, chunksize=16):
                    bad += res == (-1, -1)

    yaml_text = (
        "# D-Fire fire & smoke dataset in YOLO format (made by scripts/prepare_dfire.py)\n"
        f"path: {out.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: smoke\n"
        "  1: fire\n"
    )
    (out / "dfire.yaml").write_text(yaml_text)
    stats = {"images": dict(images), "boxes": {k: dict(v) for k, v in boxes.items()},
             "image_types": {k: dict(v) for k, v in kinds.items()}, "unreadable_images": int(bad),
             "max_side": args.max_side}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"\nDone. Dataset config: {out / 'dfire.yaml'}")


if __name__ == "__main__":
    main()
