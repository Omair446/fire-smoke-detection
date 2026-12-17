#!/usr/bin/env python3
"""
Fire & smoke detection on images, folders, videos, webcams and CCTV/RTSP streams.

Examples:
    python detect.py --source photo.jpg
    python detect.py --source big_wildfire_photo.jpg --tiles   # fine detail for thin or distant fire
    python detect.py --source folder_of_images_and_videos/
    python detect.py --source video.mp4 --stride 2
    python detect.py --source 0 --show                       # webcam
    python detect.py --source rtsp://user:pass@192.168.1.10:554/stream1 --show
    python detect.py --source video.mp4 --fire-conf 0.4 --smoke-conf 0.45 --window 2

Results go to runs/detect/<timestamp>/: annotated images/videos, JSON summaries,
an events CSV for every video and a snapshot for every alarm.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2

from firesmoke import FireSmokeDetector, Notifier, VideoProcessor, annotate_image, source_kind, summarize
from firesmoke.video import IMAGE_EXTS, VIDEO_EXTS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fire & smoke detection (YOLO + OpenCV)",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", required=True,
                   help="image, folder, video file/URL, webcam index (0) or rtsp:// stream")
    p.add_argument("--weights", default=None, help=".pt / .onnx model (default: newest in weights/)")
    p.add_argument("--fire-conf", type=float, default=0.25, help="confidence threshold for fire")
    p.add_argument("--smoke-conf", type=float, default=0.35, help="confidence threshold for smoke")
    p.add_argument("--conf", type=float, default=None, help="one threshold for both classes (overrides the two above)")
    p.add_argument("--imgsz", type=int, default=None, help="inference size (default: the size the model was trained at)")
    p.add_argument("--device", default=None, help="'cpu', '0' (GPU) ... default: auto")
    p.add_argument("--min-area", type=float, default=0.0, help="ignore boxes smaller than this share of the frame")
    p.add_argument("--tiles", action="store_true",
                   help="fine detail: also check overlapping tiles (finds thin/distant fire, ~5x slower)")
    p.add_argument("--stride", type=int, default=1, help="videos: run the model on every Nth frame")
    p.add_argument("--window", type=float, default=1.5, help="alarm voting window in seconds")
    p.add_argument("--trigger", type=float, default=0.6, help="share of window frames needed to raise an alarm")
    p.add_argument("--max-frames", type=int, default=0, help="stop videos/streams after N frames (0 = no limit)")
    p.add_argument("--show", action="store_true", help="show a live window (needs a desktop)")
    p.add_argument("--no-save", action="store_true", help="do not write annotated video")
    p.add_argument("--out", default="runs/detect", help="output root folder")
    p.add_argument("--cooldown", type=float, default=60, help="seconds between repeated alerts per class")
    return p.parse_args()


def run_images(det: FireSmokeDetector, images: list[Path], out: Path) -> list[dict]:
    rows = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  skip (unreadable): {path}")
            continue
        dets = det.detect(img)
        info = summarize(dets)
        dst = out / f"{path.stem}_detected.jpg"
        cv2.imwrite(str(dst), annotate_image(img, dets))
        rows.append({"file": str(path), "output": str(dst), **info,
                     "detections": [d.to_dict() for d in dets]})
        print(f"  {path.name}: {info['verdict']}"
              + (f"  (fire {info['max_fire_confidence']:.2f}, smoke {info['max_smoke_confidence']:.2f})"
                 if info["num_detections"] else ""))
    return rows


def main() -> None:
    a = parse_args()
    kind = source_kind(a.source)
    if kind == "missing":
        sys.exit(f"Source not found: {a.source}")

    fire_conf = a.conf if a.conf is not None else a.fire_conf
    smoke_conf = a.conf if a.conf is not None else a.smoke_conf
    det = FireSmokeDetector(a.weights, fire_conf=fire_conf, smoke_conf=smoke_conf, imgsz=a.imgsz,
                            device=a.device, min_area=a.min_area, tiled=a.tiles)
    out = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Model: {det.weights}  |  classes: {det.labels}  |  imgsz: {det.imgsz}  |  "
          f"thresholds: fire {det.class_conf['fire']}, smoke {det.class_conf['smoke']}  |  "
          f"tiles: {'on' if det.tiled else 'off'}  |  output: {out}")

    vp = VideoProcessor(det, out, stride=a.stride, window_s=a.window, trigger_ratio=a.trigger,
                        save_video=not a.no_save, show=a.show, notifier=Notifier.from_env(a.cooldown),
                        max_frames=a.max_frames)

    if kind == "image":
        rows = run_images(det, [Path(a.source)], out)
        (out / "results.json").write_text(json.dumps(rows, indent=2))
    elif kind == "folder":
        files = sorted(p for p in Path(a.source).rglob("*") if p.is_file())
        images = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
        videos = [p for p in files if p.suffix.lower() in VIDEO_EXTS]
        print(f"Found {len(images)} images and {len(videos)} videos")
        rows = run_images(det, images, out)
        if rows:
            with open(out / "images_report.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["file", "verdict", "fire", "smoke", "max_fire_conf", "max_smoke_conf", "detections"])
                for r in rows:
                    w.writerow([r["file"], r["verdict"], r["fire"], r["smoke"], r["max_fire_confidence"],
                                r["max_smoke_confidence"], r["num_detections"]])
            (out / "results.json").write_text(json.dumps(rows, indent=2))
        for v in videos:
            res = vp.run(str(v))
            print(f"  {v.name}: {res.verdict}  ->  {res.output_video}")
    else:  # video file, URL, webcam or stream
        if kind in ("webcam", "stream"):
            print("Live mode: press q in the window (with --show) or Ctrl+C to stop.")
        res = vp.run(a.source)
        print(f"\n{res.verdict}")
        print(f"Frames: {res.frames}  |  processed at {res.processing_fps} fps  |  alarms: "
              f"{sum(e['event'] == 'ALARM_ON' for e in res.events)}")
        for e in res.events:
            print(f"  {e['time_s']:7.2f}s  {e['event']:<9} {e['label']:<5} conf {e['confidence']:.2f}")
        if res.output_video:
            print(f"Annotated video: {res.output_video}")
    print(f"\nAll results saved in: {out}")


if __name__ == "__main__":
    main()
