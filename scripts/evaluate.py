#!/usr/bin/env python3
"""
Evaluate a fire & smoke model on the held-out test split.

Reports two kinds of numbers:
  1. Detection metrics per class: precision, recall, mAP50, mAP50-95 (standard YOLO metrics).
  2. Image-level alarm metrics at several confidence thresholds: how many fire/smoke images
     are caught (detection rate) and how many clean images raise a false alarm (false-alarm
     rate). These are the numbers that matter when the model drives a real alarm.

    python scripts/evaluate.py --weights weights/fire_smoke_yolo26n.pt --data datasets/dfire/dfire.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a fire & smoke detector")
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="datasets/dfire/dfire.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.25, 0.35, 0.5])
    p.add_argument("--fire-conf", type=float, default=0.25, help="operating point reported separately")
    p.add_argument("--smoke-conf", type=float, default=0.35, help="operating point reported separately")
    p.add_argument("--out", default=str(ROOT / "runs" / "eval"))
    p.add_argument("--skip-map", action="store_true", help="only compute the image-level alarm metrics")
    p.add_argument("--tiles", action="store_true", help="image-level metrics with fine-detail tiles (as detect.py --tiles)")
    return p.parse_args()


def label_files(img_paths: list[Path]) -> list[Path]:
    out = []
    for p in img_paths:
        parts = list(p.parts)
        i = len(parts) - 1 - parts[::-1].index("images")  # last 'images' folder, like Ultralytics
        parts[i] = "labels"
        out.append(Path(*parts).with_suffix(".txt"))
    return out


def rates(tp: int, fp: int, fn: int, tn: int) -> dict:
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    far = fp / (fp + tn) if fp + tn else 0.0
    return {"detection_rate": round(rec, 4), "false_alarm_rate": round(far, 4),
            "precision": round(prec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def image_level(model, cfg: dict, split: str, imgsz: int, batch: int, device, thresholds: list[float],
                op: dict[str, float], tiles_detector=None) -> dict:
    root = Path(cfg.get("path", "."))
    img_dir = root / cfg[split]
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    names = {int(k): str(v).lower() for k, v in cfg["names"].items()}
    gt = []
    for lf in label_files(imgs):
        ids = {int(float(ln.split()[0])) for ln in lf.read_text().splitlines() if ln.strip()} if lf.exists() else set()
        gt.append({names[i] for i in ids})
    model_names = {int(k): str(v).lower() for k, v in model.names.items()}
    best = []  # per image: {"fire": max_conf, "smoke": max_conf}
    chunk = 128
    if tiles_detector is not None:
        import cv2

        for i, p in enumerate(imgs):
            b = {"fire": 0.0, "smoke": 0.0}
            for d in tiles_detector.detect(cv2.imread(str(p))):
                b[d.label] = max(b[d.label], d.confidence)
            best.append(b)
            if i % 100 == 0:
                print(f"  tiled pass: {i}/{len(imgs)}", end="\r")
    for i in range(0, len(imgs) if tiles_detector is None else 0, chunk):
        results = model.predict([str(p) for p in imgs[i:i + chunk]], conf=min(thresholds + list(op.values())), imgsz=imgsz,
                                batch=batch, device=device, rect=False, verbose=False, stream=True)
        for r in results:
            b = {"fire": 0.0, "smoke": 0.0}
            if r.boxes is not None:
                for c, k in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                    lb = model_names.get(int(k))
                    if lb in b:
                        b[lb] = max(b[lb], c)
            best.append(b)
        print(f"  image-level pass: {min(i + chunk, len(imgs))}/{len(imgs)}", end="\r")
    print()
    out = {"images": len(imgs), "images_with_fire": sum("fire" in g for g in gt),
           "images_with_smoke": sum("smoke" in g for g in gt),
           "images_without_fire_or_smoke": sum(not g for g in gt), "thresholds": {}}

    def table(th: dict[str, float]) -> dict:
        row = {}
        for lb in ("fire", "smoke", "any"):
            tp = fp = fn = tn = 0
            for g, b in zip(gt, best):
                truth = bool(g) if lb == "any" else lb in g
                hit = {k: b[k] >= th[k] for k in ("fire", "smoke")}
                pred = any(hit.values()) if lb == "any" else hit[lb]
                tp += truth and pred
                fp += (not truth) and pred
                fn += truth and not pred
                tn += (not truth) and not pred
            row[lb] = rates(tp, fp, fn, tn)
        return row

    for t in thresholds if tiles_detector is None else []:  # tiled runs use the detector's own thresholds only
        out["thresholds"][str(t)] = table({"fire": t, "smoke": t})
    out["operating_point"] = {"fire_conf": op["fire"], "smoke_conf": op["smoke"], **table(op)}
    return out


def main() -> None:
    a = parse_args()
    from ultralytics import YOLO

    cfg = yaml.safe_load(Path(a.data).read_text())
    if "path" not in cfg:
        cfg["path"] = str(Path(a.data).parent)
    model = YOLO(a.weights, task="detect")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"weights": str(a.weights), "split": a.split, "imgsz": a.imgsz}

    if not a.skip_map:
        m = model.val(data=a.data, split=a.split, imgsz=a.imgsz, batch=a.batch, device=a.device,
                      project=str(out_dir), name=f"{Path(a.weights).stem}_{a.split}_{a.imgsz}", exist_ok=True,
                      plots=True, verbose=False)
        per_class = {}
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            per_class[m.names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                          "mAP50": round(float(ap50), 4), "mAP50-95": round(float(ap), 4)}
        report["detection"] = {"precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
                               "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
                               "per_class": per_class,
                               "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()}}

    tiles_detector = None
    if a.tiles:
        import sys

        sys.path.insert(0, str(ROOT))
        from firesmoke import FireSmokeDetector

        # exactly what detect.py --tiles does at these thresholds (tile boxes need fire_conf + 0.05 and support)
        tiles_detector = FireSmokeDetector(a.weights, fire_conf=a.fire_conf, smoke_conf=a.smoke_conf, imgsz=a.imgsz,
                                           device=a.device, tiled=True)
    report["image_level"] = image_level(model, cfg, a.split, a.imgsz, a.batch, a.device, a.thresholds,
                                        {"fire": a.fire_conf, "smoke": a.smoke_conf}, tiles_detector)
    report["tiles"] = a.tiles
    path = out_dir / f"report_{Path(a.weights).stem}_{a.split}_{a.imgsz}{'_tiles' if a.tiles else ''}.json"
    path.write_text(json.dumps(report, indent=2))

    # readable summary
    if "detection" in report:
        d = report["detection"]
        print(f"\nDetection ({a.split}, imgsz {a.imgsz}): P {d['precision']:.3f}  R {d['recall']:.3f}  "
              f"mAP50 {d['mAP50']:.3f}  mAP50-95 {d['mAP50-95']:.3f}")
        for k, v in d["per_class"].items():
            print(f"  {k:<6} P {v['precision']:.3f}  R {v['recall']:.3f}  mAP50 {v['mAP50']:.3f}  "
                  f"mAP50-95 {v['mAP50-95']:.3f}")
    il = report["image_level"]
    print(f"\nImage-level alarm metrics on {il['images']} images "
          f"({il['images_without_fire_or_smoke']} with no fire or smoke):")
    for t, row in il["thresholds"].items():
        print(f"  conf {t}: " + "  |  ".join(
            f"{lb}: caught {v['detection_rate']:.1%}, false alarms {v['false_alarm_rate']:.1%}"
            for lb, v in row.items()))
    opp = il["operating_point"]
    print(f"  operating point (fire >= {opp['fire_conf']}, smoke >= {opp['smoke_conf']}): " + "  |  ".join(
        f"{lb}: caught {opp[lb]['detection_rate']:.1%}, false alarms {opp[lb]['false_alarm_rate']:.1%}"
        for lb in ("fire", "smoke", "any")))
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    main()
