"""Drawing helpers: boxes, labels and a status banner, sized relative to the frame."""
from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection

# BGR colors
COLORS = {"fire": (0, 69, 255), "smoke": (230, 160, 30)}
LEVEL_COLORS = {"alarm": (40, 40, 230), "warning": (0, 165, 255), "clear": (80, 175, 60)}
FONT = cv2.FONT_HERSHEY_DUPLEX


def _scale(frame: np.ndarray) -> float:
    return max(0.45, min(frame.shape[:2]) / 720)


def banner_height(frame: np.ndarray) -> int:
    return max(28, round(44 * _scale(frame)))


def draw_detections(frame: np.ndarray, detections: list[Detection], top_margin: int = 0) -> np.ndarray:
    """Draw boxes with 'label 0.87' tags. Tags never go above top_margin (keeps them clear of the banner)."""
    s = _scale(frame)
    thick = max(2, round(2.2 * s))
    fs = 0.6 * s
    for d in detections:
        x1, y1, x2, y2 = d.box
        color = COLORS.get(d.label, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        text = f"{d.label} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, FONT, fs, max(1, thick // 2))
        pad = max(3, round(4 * s))
        top = y1 - th - 2 * pad
        if top < top_margin:  # no room above the box: put the tag inside it, below the banner
            top = max(y1, top_margin)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 2 * pad, top + th + 2 * pad), color, -1)
        cv2.putText(frame, text, (x1 + pad, top + th + pad), FONT, fs, (255, 255, 255),
                    max(1, thick // 2), cv2.LINE_AA)
    return frame


def draw_banner(frame: np.ndarray, level: str, text: str, right_text: str = "") -> np.ndarray:
    """Semi-transparent status strip across the top of the frame."""
    h, w = frame.shape[:2]
    s = _scale(frame)
    bh = banner_height(frame)
    roi = frame[0:bh, 0:w]
    overlay = np.zeros_like(roi)
    color = LEVEL_COLORS.get(level, (90, 90, 90))
    if level == "alarm":
        overlay[:] = color
        cv2.addWeighted(overlay, 0.75, roi, 0.25, 0, dst=roi)
    else:
        cv2.addWeighted(overlay, 0.55, roi, 0.45, 0, dst=roi)
        r = max(5, round(8 * s))
        cv2.circle(frame, (round(bh / 2), bh // 2), r, color, -1, cv2.LINE_AA)
    fs = 0.75 * s
    tk = max(1, round(1.6 * s))
    x0 = round(bh * 0.95) if level != "alarm" else round(14 * s)
    (_, th), _ = cv2.getTextSize(text, FONT, fs, tk)
    cv2.putText(frame, text, (x0, (bh + th) // 2), FONT, fs, (255, 255, 255), tk, cv2.LINE_AA)
    if right_text:
        fs2 = 0.55 * s
        (tw2, th2), _ = cv2.getTextSize(right_text, FONT, fs2, 1)
        cv2.putText(frame, right_text, (w - tw2 - round(12 * s), (bh + th2) // 2), FONT, fs2,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return frame


def annotate_image(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Boxes plus a one-line verdict banner, for still images."""
    out = draw_detections(frame.copy(), detections, top_margin=banner_height(frame))
    labels = {d.label for d in detections}
    if "fire" in labels:
        level, text = "alarm", "FIRE DETECTED"
    elif "smoke" in labels:
        level, text = "alarm", "SMOKE DETECTED"
    else:
        level, text = "clear", "No fire or smoke"
    best = max((d.confidence for d in detections), default=0.0)
    return draw_banner(out, level, text, f"max conf {best:.2f}" if detections else "")
