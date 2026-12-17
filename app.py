#!/usr/bin/env python3
"""
Fire & smoke detection web app (Gradio). Works in a phone browser too.

    python app.py              # open http://127.0.0.1:7860
    python app.py --share      # public link: use this on Colab/Kaggle and open it on your phone
"""
from __future__ import annotations

import argparse
import tempfile
import threading
from pathlib import Path

import cv2
import gradio as gr

from firesmoke import FireSmokeDetector, Notifier, VideoProcessor, annotate_image, summarize

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"

CSS = """
.verdict {border-radius: 10px; padding: 14px 18px; font-size: 1.25rem; font-weight: 700; color: #fff;}
.verdict small {display:block; font-weight:400; font-size:0.9rem; opacity:0.92; margin-top:4px;}
.v-fire {background:#d7263d;} .v-smoke {background:#e07a1f;} .v-clear {background:#2e8b57;} .v-idle {background:#5b6470;}
"""


def verdict_html(title: str, detail: str = "", kind: str = "idle") -> str:
    return f'<div class="verdict v-{kind}">{title}<small>{detail}</small></div>'


def build_app(det: FireSmokeDetector) -> gr.Blocks:
    lock = threading.Lock()  # one request at a time touches the shared model settings

    def on_image(image, fire_conf, smoke_conf, tiles):
        if image is None:
            return None, verdict_html("Upload or take a photo first"), []
        with lock:
            det.set_thresholds(fire_conf, smoke_conf)
            det.tiled = bool(tiles)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            dets = det.detect(bgr)
        info = summarize(dets)
        out = cv2.cvtColor(annotate_image(bgr, dets), cv2.COLOR_BGR2RGB)
        if info["fire"]:
            html = verdict_html("FIRE DETECTED", f"best confidence {info['max_fire_confidence']:.2f}"
                                + (f" · smoke {info['max_smoke_confidence']:.2f}" if info["smoke"] else ""), "fire")
        elif info["smoke"]:
            html = verdict_html("SMOKE DETECTED", f"best confidence {info['max_smoke_confidence']:.2f}", "smoke")
        else:
            html = verdict_html("No fire or smoke", f"nothing above fire {fire_conf:.2f} / smoke {smoke_conf:.2f}", "clear")
        rows = [[d.label, round(d.confidence, 3), *d.box] for d in dets]
        return out, html, rows

    def on_video(video, fire_conf, smoke_conf, stride, window, tiles, progress=gr.Progress()):
        if not video:
            return None, verdict_html("Upload a video first"), []
        out_dir = Path(tempfile.mkdtemp(prefix="firesmoke_"))
        with lock:
            det.set_thresholds(fire_conf, smoke_conf)
            det.tiled = bool(tiles)
            vp = VideoProcessor(det, out_dir, stride=int(stride), window_s=float(window),
                                notifier=Notifier(console=False))
            res = vp.run(video, name="video", progress=lambda f: progress(f, desc="Analysing video"))
        n_on = sum(e["event"] == "ALARM_ON" for e in res.events)
        detail = (f"{res.frames} frames · {res.duration_s:.1f}s · processed at {res.processing_fps:.1f} fps"
                  f" · {n_on} alarm(s)")
        kind = "fire" if "FIRE" in res.verdict else "smoke" if "SMOKE" in res.verdict else "clear"
        rows = [[e["event"], e["label"], e["time_s"], e["confidence"]] for e in res.events]
        return res.output_video, verdict_html(res.verdict, detail, kind), rows

    with gr.Blocks(title="Fire & Smoke Detection") as demo:
        gr.Markdown(
            "# 🔥 Fire & Smoke Detection\n"
            f"YOLO model `{det.weights.name}` (input {det.imgsz} px) · classes: **fire**, **smoke**. "
            "Images are checked frame by frame; videos use a temporal alarm so a single odd frame "
            "does not raise a false alarm."
        )
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column():
                    img_in = gr.Image(type="numpy", sources=["upload", "webcam", "clipboard"], label="Photo")
                    with gr.Row():
                        img_fire = gr.Slider(0.05, 0.95, value=det.class_conf["fire"], step=0.05, label="Fire threshold")
                        img_smoke = gr.Slider(0.05, 0.95, value=det.class_conf["smoke"], step=0.05, label="Smoke threshold")
                    img_tiles = gr.Checkbox(value=True, label="Fine detail: also check overlapping tiles "
                                            "(finds thin or distant fire, ~5x slower)")
                    img_btn = gr.Button("Detect", variant="primary")
                with gr.Column():
                    img_out = gr.Image(label="Result")
                    img_verdict = gr.HTML(verdict_html("Waiting for an image"))
                    img_table = gr.Dataframe(headers=["label", "confidence", "x1", "y1", "x2", "y2"],
                                             label="Detections", interactive=False)
            examples = sorted(str(p) for p in SAMPLES.glob("*.jpg"))
            if examples:
                gr.Examples(examples=examples, inputs=img_in, label="Try a sample")
            img_btn.click(on_image, [img_in, img_fire, img_smoke, img_tiles], [img_out, img_verdict, img_table])

        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column():
                    vid_in = gr.Video(sources=["upload"], label="Video (mp4, mov, avi ...)")
                    with gr.Row():
                        vid_fire = gr.Slider(0.05, 0.95, value=det.class_conf["fire"], step=0.05, label="Fire threshold")
                        vid_smoke = gr.Slider(0.05, 0.95, value=det.class_conf["smoke"], step=0.05, label="Smoke threshold")
                    vid_stride = gr.Slider(1, 10, value=1, step=1,
                                           label="Analyse every Nth frame (higher = faster on CPU)")
                    vid_window = gr.Slider(0.5, 5.0, value=1.5, step=0.5, label="Alarm window (seconds)")
                    vid_tiles = gr.Checkbox(value=False, label="Fine detail tiles (~5x slower)")
                    vid_btn = gr.Button("Analyse video", variant="primary")
                with gr.Column():
                    vid_out = gr.Video(label="Annotated video")
                    vid_verdict = gr.HTML(verdict_html("Waiting for a video"))
                    vid_table = gr.Dataframe(headers=["event", "label", "time (s)", "confidence"],
                                             label="Alarm events", interactive=False)
            sample_videos = sorted(str(p) for p in SAMPLES.glob("*.mp4"))
            if sample_videos:
                gr.Examples(examples=sample_videos, inputs=vid_in, label="Try a sample")
            vid_btn.click(on_video, [vid_in, vid_fire, vid_smoke, vid_stride, vid_window, vid_tiles],
                          [vid_out, vid_verdict, vid_table])

        gr.Markdown("Tip: on a phone, tap the photo box to use your camera. On a CPU, long videos take a "
                    "while; raise 'Analyse every Nth frame' to speed up.")
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Fire & smoke detection web app")
    p.add_argument("--weights", default=None, help=".pt / .onnx model (default: newest in weights/)")
    p.add_argument("--fire-conf", type=float, default=0.25)
    p.add_argument("--smoke-conf", type=float, default=0.35)
    p.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    p.add_argument("--device", default=None)
    p.add_argument("--share", action="store_true", help="create a public link (Colab, Kaggle, phone)")
    p.add_argument("--host", default=None, help="0.0.0.0 to allow other devices on your network")
    p.add_argument("--port", type=int, default=None, help="default 7860")
    a = p.parse_args()
    det = FireSmokeDetector(a.weights, fire_conf=a.fire_conf, smoke_conf=a.smoke_conf, imgsz=a.imgsz, device=a.device)
    demo = build_app(det)
    demo.queue(default_concurrency_limit=1).launch(
        share=a.share, server_name=a.host, server_port=a.port,
        theme=gr.themes.Soft(primary_hue="orange"), css=CSS,
    )


if __name__ == "__main__":
    main()
