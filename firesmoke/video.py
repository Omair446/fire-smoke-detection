"""
Video, webcam and CCTV-stream processing: detection + temporal alarm + annotated output,
alarm snapshots, an events CSV and a JSON summary.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .alarm import TemporalAlarm
from .detector import FireSmokeDetector
from .draw import banner_height, draw_banner, draw_detections
from .notify import Notifier

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v", ".mpeg", ".mpg", ".3gp", ".ts"}


def source_kind(source: str) -> str:
    """webcam | stream | image | video | folder | missing"""
    s = str(source)
    if s.isdigit():
        return "webcam"
    low = s.lower()
    if low.startswith(("rtsp://", "rtmp://", "udp://", "tcp://")):
        return "stream"
    if low.startswith(("http://", "https://")):
        return "video" if Path(low.split("?")[0]).suffix in VIDEO_EXTS else "stream"
    p = Path(s)
    if p.is_dir():
        return "folder"
    if not p.exists():
        return "missing"
    if p.suffix.lower() in IMAGE_EXTS:
        return "image"
    return "video"


# ---------------------------------------------------------------- output video writer
_FFMPEG: str | None | bool = False  # False = not looked up yet


def find_ffmpeg() -> str | None:
    """System ffmpeg with libx264, else the one bundled with imageio-ffmpeg, else None."""
    global _FFMPEG
    if _FFMPEG is not False:
        return _FFMPEG  # type: ignore[return-value]
    candidates = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    _FFMPEG = None
    for exe in filter(None, candidates):
        try:
            enc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
            if "libx264" in enc:
                _FFMPEG = exe
                break
        except Exception:
            continue
    return _FFMPEG


class VideoSink:
    """
    Writes an H.264 .mp4 through ffmpeg (plays in browsers, phones and WhatsApp).
    Falls back to OpenCV's mp4v writer when ffmpeg is not available.
    """

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        self.path = Path(path)
        self.size = size
        w, h = size
        ff = find_ffmpeg()
        self.proc = None
        self.writer = None
        if ff:
            cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.writer.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.writer:
            self.writer.release()


# ---------------------------------------------------------------- live-stream reader
class LatestFrameReader:
    """
    Reads a webcam / RTSP stream in a background thread and always hands out the newest
    frame, so slow hardware never builds up delay. Reconnects if the stream drops.
    """

    def __init__(self, source: str | int, reconnect_s: float = 3.0, max_retries: int = 20) -> None:
        self.source = source
        self.reconnect_s = reconnect_s
        self.max_retries = max_retries
        self.cap = self._open()
        self.frame: np.ndarray | None = None
        self.seq = 0
        self.alive = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self) -> None:
        retries = 0
        while self.alive:
            ok, frame = self.cap.read()
            if not ok:
                retries += 1
                if retries > self.max_retries:
                    print("[stream] giving up: no frames")
                    self.alive = False
                    break
                print(f"[stream] no frame, reconnecting in {self.reconnect_s:.0f}s ({retries}/{self.max_retries})")
                self.cap.release()
                time.sleep(self.reconnect_s)
                self.cap = self._open()
                continue
            retries = 0
            with self.lock:
                self.frame, self.seq = frame, self.seq + 1

    def read(self, last_seq: int, timeout: float = 10.0) -> tuple[int, np.ndarray | None]:
        """Wait for a frame newer than last_seq."""
        t0 = time.time()
        while self.alive and time.time() - t0 < timeout:
            with self.lock:
                if self.seq > last_seq and self.frame is not None:
                    return self.seq, self.frame.copy()
            time.sleep(0.005)
        return last_seq, None

    def fps(self) -> float:
        return self.cap.get(cv2.CAP_PROP_FPS) or 0.0

    def close(self) -> None:
        self.alive = False
        self.thread.join(timeout=2)
        self.cap.release()


# ---------------------------------------------------------------- processor
@dataclass
class VideoResult:
    source: str
    output_video: str | None
    frames: int
    video_fps: float
    duration_s: float
    processing_fps: float
    frames_with_fire: int
    frames_with_smoke: int
    max_fire_confidence: float
    max_smoke_confidence: float
    events: list[dict] = field(default_factory=list)
    snapshots: list[str] = field(default_factory=list)
    verdict: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m):02d}:{s:04.1f}"


class VideoProcessor:
    def __init__(
        self,
        detector: FireSmokeDetector,
        out_dir: str | Path = "runs/detect",
        stride: int = 1,
        window_s: float = 1.5,
        trigger_ratio: float = 0.6,
        release_ratio: float = 0.15,
        save_video: bool = True,
        show: bool = False,
        notifier: Notifier | None = None,
        max_frames: int = 0,
    ) -> None:
        self.detector = detector
        self.out_dir = Path(out_dir)
        self.stride = max(1, stride)
        self.alarm_cfg = dict(window_s=window_s, trigger_ratio=trigger_ratio, release_ratio=release_ratio)
        self.save_video = save_video
        self.show = show
        self.notifier = notifier or Notifier(console=True)
        self.max_frames = max_frames

    def run(self, source: str | int, name: str | None = None,
            progress: Callable[[float], None] | None = None) -> VideoResult:
        kind = source_kind(str(source))
        live = kind in ("webcam", "stream")
        src = int(source) if kind == "webcam" else str(source)
        name = name or ("webcam" + str(source) if kind == "webcam" else
                        "stream" if kind == "stream" else Path(str(source)).stem)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        snap_dir = self.out_dir / "snapshots"

        reader = None
        cap = None
        if live:
            reader = LatestFrameReader(src)
            fps = reader.fps() if 1 <= reader.fps() <= 120 else 15.0
            total = 0
        else:
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise IOError(f"Cannot open video: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 240 else 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        alarm = TemporalAlarm(**self.alarm_cfg)
        sink: VideoSink | None = None
        out_video = self.out_dir / f"{name}_detected.mp4"
        events: list[dict] = []
        snapshots: list[str] = []
        csv_path = self.out_dir / f"{name}_events.csv"
        csv_file = open(csv_path, "w", newline="")
        log = csv.writer(csv_file)
        log.writerow(["wall_time", "event", "label", "frame", "time_s", "confidence", "snapshot"])

        frames = fire_frames = smoke_frames = 0
        max_fire = max_smoke = 0.0
        dets = []
        pending: list[np.ndarray] = []
        seq = 0
        t_start = time.time()
        proc_fps = 0.0
        try:
            while True:
                if live:
                    seq, frame = reader.read(seq)
                    if frame is None:
                        break
                    t_video = time.time() - t_start
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t_video = frames / fps
                idx = frames
                frames += 1

                if live or idx % self.stride == 0:
                    dets = self.detector.detect(frame)
                    new_events = alarm.update(dets, idx, t_video)
                else:
                    new_events = []  # reuse last detections on skipped frames

                if any(d.label == "fire" for d in dets):
                    fire_frames += 1
                    max_fire = max(max_fire, max(d.confidence for d in dets if d.label == "fire"))
                if any(d.label == "smoke" for d in dets):
                    smoke_frames += 1
                    max_smoke = max(max_smoke, max(d.confidence for d in dets if d.label == "smoke"))

                elapsed = time.time() - t_start
                proc_fps = frames / elapsed if elapsed > 0 else 0.0
                annotated = draw_detections(frame.copy(), dets, top_margin=banner_height(frame))
                level, text = alarm.status()
                right = f"{_fmt_time(t_video)}  |  {proc_fps:.1f} fps" if live else _fmt_time(t_video)
                draw_banner(annotated, level, text, right)

                for ev in new_events:
                    snap = ""
                    if ev.kind == "ALARM_ON":
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        snap = str(snap_dir / f"{name}_{ev.label}_{idx:06d}.jpg")
                        cv2.imwrite(snap, annotated)
                        snapshots.append(snap)
                        self.notifier.alarm(ev, str(source), snap)
                    rec = {**ev.to_dict(), "snapshot": snap}
                    events.append(rec)
                    log.writerow([datetime.now().isoformat(timespec="seconds"), ev.kind, ev.label, ev.frame,
                                  f"{ev.time_s:.2f}", f"{ev.confidence:.3f}", snap])
                    csv_file.flush()

                if self.save_video:
                    if sink is None and not live:
                        sink = VideoSink(out_video, fps, annotated.shape[1::-1])
                    elif sink is None:
                        # live: measure the real processing rate first so playback speed is right
                        pending.append(annotated)
                        if len(pending) >= 15:
                            sink = VideoSink(out_video, max(1.0, proc_fps), annotated.shape[1::-1])
                            for f in pending:
                                sink.write(f)
                            pending.clear()
                        annotated = None
                    if sink is not None and annotated is not None:
                        sink.write(annotated)

                if self.show and (annotated is not None or pending):
                    try:
                        cv2.imshow("Fire & Smoke Detection (q to quit)",
                                   annotated if annotated is not None else pending[-1])
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        print("[video] no display available, turning --show off")
                        self.show = False

                if progress and total:
                    progress(min(1.0, frames / total))
                if self.max_frames and frames >= self.max_frames:
                    break
        except KeyboardInterrupt:
            print("\n[video] stopped by user")
        finally:
            if reader:
                reader.close()
            if cap:
                cap.release()
            if pending and self.save_video:  # short live run: flush what we have
                sink = VideoSink(out_video, max(1.0, proc_fps), pending[0].shape[1::-1])
                for f in pending:
                    sink.write(f)
            if sink:
                sink.close()
            csv_file.close()
            if self.show:
                cv2.destroyAllWindows()

        duration = (time.time() - t_start) if live else frames / fps
        fire_on = [e for e in events if e["event"] == "ALARM_ON" and e["label"] == "fire"]
        smoke_on = [e for e in events if e["event"] == "ALARM_ON" and e["label"] == "smoke"]
        if fire_on:
            verdict = f"FIRE ALARM raised at {_fmt_time(fire_on[0]['time_s'])}"
        elif smoke_on:
            verdict = f"SMOKE ALARM raised at {_fmt_time(smoke_on[0]['time_s'])}"
        elif fire_frames or smoke_frames:
            verdict = "Fire/smoke seen briefly but not confirmed (no alarm)"
        else:
            verdict = "No fire or smoke detected"
        result = VideoResult(
            source=str(source), output_video=str(out_video) if sink else None, frames=frames,
            video_fps=round(fps, 2), duration_s=round(duration, 2), processing_fps=round(proc_fps, 2),
            frames_with_fire=fire_frames, frames_with_smoke=smoke_frames,
            max_fire_confidence=round(max_fire, 4), max_smoke_confidence=round(max_smoke, 4),
            events=events, snapshots=snapshots, verdict=verdict,
        )
        (self.out_dir / f"{name}_summary.json").write_text(json.dumps(result.to_dict(), indent=2))
        return result
