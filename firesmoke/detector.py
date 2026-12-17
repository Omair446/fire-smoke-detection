"""Fire and smoke detector: a thin, safe wrapper around an Ultralytics YOLO model."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def default_weights() -> Path:
    """weights/fire_smoke_best.pt if you trained one, else the newest .pt/.onnx in weights/."""
    wdir = PACKAGE_ROOT / "weights"
    preferred = wdir / "fire_smoke_best.pt"
    if preferred.exists():
        return preferred
    found = sorted(list(wdir.glob("*.pt")) + list(wdir.glob("*.onnx")),
                   key=lambda p: (p.suffix != ".pt", -p.stat().st_mtime))
    return found[0] if found else preferred


@dataclass
class Detection:
    """One detected fire or smoke region, in pixel coordinates of the input frame."""

    label: str          # "fire" or "smoke"
    confidence: float   # 0..1
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    area_fraction: float  # box area / frame area, useful to ignore tiny specks

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 4)
        d["area_fraction"] = round(self.area_fraction, 5)
        return d


class FireSmokeDetector:
    """
    Loads a trained YOLO fire/smoke model (.pt, .onnx, OpenVINO folder, ...) and returns
    clean Detection objects with per-class confidence thresholds.

    Example:
        det = FireSmokeDetector("weights/fire_smoke_yolo26n.pt", fire_conf=0.25, smoke_conf=0.35)
        detections = det.detect(cv2.imread("room.jpg"))
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        fire_conf: float = 0.25,
        smoke_conf: float = 0.35,
        imgsz: int | None = None,
        iou: float = 0.5,
        device: str | None = None,
        min_area: float = 0.0,
        tiled: bool = False,
        tile_overlap: float = 0.25,
        tile_margin: float = 0.05,
        tile_support: float = 0.10,
    ) -> None:
        from ultralytics import YOLO  # imported here so the package imports fast

        weights = Path(weights) if weights else default_weights()
        if not weights.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights}. Train a model (scripts/train.py) "
                "or point --weights at the .pt/.onnx file."
            )
        self.weights = weights
        self.model = YOLO(str(weights), task="detect")
        self.names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        unknown = set(self.names.values()) - {"fire", "smoke"}
        if unknown:
            print(f"[FireSmokeDetector] note: model also has classes {sorted(unknown)}; they are ignored")
        # smoke is the noisier class (fog, cloud, steam), so it gets a slightly higher default threshold
        self.class_conf = {"fire": fire_conf, "smoke": smoke_conf}
        self.imgsz = imgsz or self._trained_imgsz(weights)
        self.iou = iou
        self.device = device
        self.min_area = min_area
        # Tiled ("fine detail") mode: the whole frame plus a 2x2 grid of overlapping tiles (3x3 for frames over
        # 1600 px). Each tile is seen at ~2-3x more resolution, so thin fire lines that vanish when a big photo is
        # shrunk to the model's input size are found. Tiles look for FIRE only: zoomed-in fog, haze and cloud look
        # like smoke and quadrupled smoke false alarms in testing. A tile's fire box needs `tile_margin` more
        # confidence, and is kept only where the full frame also shows at least a faint fire (>= tile_support):
        # a bright sun, zoomed in, can look like flame, but the full view then shows no fire at all.
        # Costs 5-10 model passes per frame.
        self.tiled = tiled
        self.tile_overlap = tile_overlap
        self.tile_margin = tile_margin
        self.tile_support = tile_support

    def _trained_imgsz(self, weights: Path) -> int:
        """Use the image size the model was trained (or exported) at: it scores best there."""
        size = self.model.overrides.get("imgsz")
        if not size and weights.suffix == ".onnx":
            try:
                import onnxruntime as ort

                shape = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"]).get_inputs()[0].shape
                size = shape[2] if isinstance(shape[2], int) else None
            except Exception:
                size = None
        if isinstance(size, (list, tuple)):
            size = max(size)
        return int(size) if size else 640

    def set_thresholds(self, fire: float | None = None, smoke: float | None = None) -> None:
        if fire is not None:
            self.class_conf["fire"] = fire
        if smoke is not None:
            self.class_conf["smoke"] = smoke

    @property
    def labels(self) -> list[str]:
        return [n for n in self.names.values() if n in ("fire", "smoke")]

    def _predict(self, frames: list[np.ndarray], conf: float | None = None):
        return self.model.predict(
            frames,
            conf=conf if conf is not None else min(self.class_conf.values()),
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            rect=False,  # square letterbox, as in training, the ONNX export and the browser demo
            verbose=False,
        )

    def _parse(self, result, frame_shape: tuple[int, ...], offset: tuple[int, int] = (0, 0),
               labels: tuple[str, ...] = ("fire", "smoke"), margin: float = 0.0,
               min_conf: float | None = None) -> list[Detection]:
        """Boxes of one result, shifted by `offset` (for tiles) into the frame's pixel coordinates."""
        h, w = frame_shape[:2]
        ox, oy = offset
        out: list[Detection] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            label = self.names.get(int(k), str(k))
            if label not in labels or c < (min_conf if min_conf is not None else self.class_conf[label] + margin):
                continue
            x1, y1 = max(0, int(x1 + ox)), max(0, int(y1 + oy))
            x2, y2 = min(w - 1, int(x2 + ox)), min(h - 1, int(y2 + oy))
            area = max(0, x2 - x1) * max(0, y2 - y1) / float(w * h)
            if area < self.min_area or x2 <= x1 or y2 <= y1:
                continue
            out.append(Detection(label, float(c), (x1, y1, x2, y2), area))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    def tile_windows(self, shape: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
        """Overlapping grid windows (x1, y1, x2, y2): 2x2, or 3x3 when the frame is larger than 1600 px."""
        h, w = shape[:2]
        n = 3 if max(h, w) > 1600 else 2
        o = self.tile_overlap
        tw, th = round(w / (n - (n - 1) * o)), round(h / (n - (n - 1) * o))
        xs = [round(i * (w - tw) / (n - 1)) for i in range(n)]
        ys = [round(i * (h - th) / (n - 1)) for i in range(n)]
        return [(x, y, x + tw, y + th) for y in ys for x in xs]

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect fire/smoke in one BGR image (as read by cv2)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if not self.tiled:
            return self._parse(self._predict([frame_bgr])[0], frame_bgr.shape)
        low = min(min(self.class_conf.values()), self.tile_support)
        full = self._predict([frame_bgr], conf=low)[0]
        found = self._parse(full, frame_bgr.shape)  # same boxes as untiled mode
        support = self._parse(full, frame_bgr.shape, labels=("fire",), min_conf=self.tile_support)
        windows = self.tile_windows(frame_bgr.shape)
        crops = [frame_bgr[y1:y2, x1:x2] for x1, y1, x2, y2 in windows]  # equal sizes: one batch
        for r, (x1, y1, _, _) in zip(self._predict(crops), windows):
            for t in self._parse(r, frame_bgr.shape, (x1, y1), labels=("fire",), margin=self.tile_margin):
                if any(_overlap(t.box, s.box) for s in support):
                    found.append(t)
        return merge_detections(found, self.iou)

    def detect_batch(self, frames: Iterable[np.ndarray]) -> list[list[Detection]]:
        frames = list(frames)
        if not frames:
            return []
        if self.tiled:
            return [self.detect(f) for f in frames]
        return [self._parse(r, f.shape) for r, f in zip(self._predict(frames), frames)]


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def merge_detections(dets: list[Detection], iou: float = 0.5, overlap: float = 0.3) -> list[Detection]:
    """
    Combine the full-frame boxes with the tiles' fire boxes. Highest confidence first; a fire box that overlaps a
    kept fire box (IoU > iou, or > overlap of the smaller box) is a piece of the same fire seen by another tile, so
    the kept box grows to cover both. Smoke boxes come only from the full frame and pass through unchanged.
    """
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda x: x.confidence, reverse=True):
        if d.label != "fire":
            keep.append(d)
            continue
        x1, y1, x2, y2 = d.box
        a = max(1, (x2 - x1) * (y2 - y1))
        for i, k in enumerate(keep):
            if k.label != "fire":
                continue
            kx1, ky1, kx2, ky2 = k.box
            iw, ih = min(x2, kx2) - max(x1, kx1), min(y2, ky2) - max(y1, ky1)
            if iw <= 0 or ih <= 0:
                continue
            inter, ka = iw * ih, max(1, (kx2 - kx1) * (ky2 - ky1))
            if inter / (a + ka - inter) > iou or inter / min(a, ka) > overlap:
                ub = (min(x1, kx1), min(y1, ky1), max(x2, kx2), max(y2, ky2))
                ua = (ub[2] - ub[0]) * (ub[3] - ub[1])
                keep[i] = Detection(k.label, k.confidence, ub, k.area_fraction * ua / ka)
                break
        else:
            keep.append(d)
    return keep


def summarize(detections: list[Detection]) -> dict:
    """Image-level verdict: which classes were found and their best confidence."""
    best = {"fire": 0.0, "smoke": 0.0}
    for d in detections:
        best[d.label] = max(best.get(d.label, 0.0), d.confidence)
    if best["fire"] > 0:
        verdict = "FIRE DETECTED"
    elif best["smoke"] > 0:
        verdict = "SMOKE DETECTED"
    else:
        verdict = "NO FIRE OR SMOKE"
    return {
        "verdict": verdict,
        "fire": best["fire"] > 0,
        "smoke": best["smoke"] > 0,
        "max_fire_confidence": round(best["fire"], 4),
        "max_smoke_confidence": round(best["smoke"], 4),
        "num_detections": len(detections),
    }
