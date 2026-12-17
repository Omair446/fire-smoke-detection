#!/usr/bin/env python3
"""
Export the trained model for deployment.

    python scripts/export.py --weights weights/fire_smoke_yolo26n.pt                  # ONNX (any OS, onnxruntime)
    python scripts/export.py --weights weights/fire_smoke_yolo26n.pt --format openvino # fast on Intel CPUs
    python scripts/export.py --weights weights/fire_smoke_yolo26n.pt --format tflite   # Android apps
    python scripts/export.py --weights weights/fire_smoke_yolo26n.pt --format ncnn     # Raspberry Pi / ARM
    python scripts/export.py --weights weights/fire_smoke_yolo26n.pt --format engine --half  # NVIDIA TensorRT

Every exported model works with detect.py and app.py through --weights.
"""
from __future__ import annotations

import argparse

FORMATS = ["onnx", "openvino", "tflite", "ncnn", "engine", "coreml", "torchscript", "saved_model"]


def main() -> None:
    p = argparse.ArgumentParser(description="Export a fire & smoke model")
    p.add_argument("--weights", required=True)
    p.add_argument("--format", default="onnx", choices=FORMATS)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (GPU / TensorRT / OpenVINO)")
    p.add_argument("--int8", action="store_true", help="INT8 quantisation (needs --data for calibration)")
    p.add_argument("--data", default=None, help="dataset YAML for INT8 calibration")
    p.add_argument("--dynamic", action="store_true", help="dynamic input size (ONNX/TensorRT)")
    a = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights)
    kwargs = dict(format=a.format, imgsz=a.imgsz, half=a.half, int8=a.int8, dynamic=a.dynamic)
    if a.data:
        kwargs["data"] = a.data
    if a.format == "onnx":
        kwargs["simplify"] = True
    path = model.export(**kwargs)
    print(f"\nExported: {path}\nUse it with:  python detect.py --weights {path} --source <image/video>")


if __name__ == "__main__":
    main()
