"""
Temporal alarm logic for video and live streams.

A single frame can fool any detector (a red light, a sunset reflection, a camera flash).
Real fire and smoke persist, so the alarm only switches ON when a class is seen in most
frames of the last `window_s` seconds, and only switches OFF after it has mostly gone
(hysteresis). This removes most one-frame false alarms while delaying a real alert by
only about the window length.

The window is measured in seconds (video timestamps or wall-clock time), so it works the
same at 30 fps on a GPU and at 3 fps on a Raspberry Pi.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .detector import Detection


@dataclass
class AlarmEvent:
    kind: str          # "ALARM_ON" or "ALARM_OFF"
    label: str         # "fire" or "smoke"
    frame: int
    time_s: float      # video time (files) or seconds since start (live)
    confidence: float  # peak confidence while the alarm was building / active

    def to_dict(self) -> dict:
        return {"event": self.kind, "label": self.label, "frame": self.frame,
                "time_s": round(self.time_s, 2), "confidence": round(self.confidence, 3)}


@dataclass
class _Track:
    history: deque = field(default_factory=deque)  # (time_s, best_conf)
    active: bool = False
    peak: float = 0.0


@dataclass
class TemporalAlarm:
    """
    window_s:      voting window in seconds
    trigger_ratio: share of frames in the window that must contain the class to raise the alarm
    release_ratio: the alarm clears when that share falls to this level or below
    min_frames:    never decide on fewer frames than this (very slow streams)
    """

    window_s: float = 1.5
    trigger_ratio: float = 0.6
    release_ratio: float = 0.15
    min_frames: int = 3
    labels: tuple[str, ...] = ("fire", "smoke")
    _tracks: dict[str, _Track] = field(default_factory=dict, init=False)
    _t0: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._tracks = {lb: _Track() for lb in self.labels}

    def update(self, detections: list[Detection], frame: int, time_s: float) -> list[AlarmEvent]:
        events: list[AlarmEvent] = []
        if self._t0 is None:
            self._t0 = time_s
        watched = time_s - self._t0
        for lb, tr in self._tracks.items():
            best = max((d.confidence for d in detections if d.label == lb), default=0.0)
            tr.history.append((time_s, best))
            # keep the last window_s seconds, but never fewer than min_frames frames
            while len(tr.history) > self.min_frames and tr.history[0][0] < time_s - self.window_s:
                tr.history.popleft()
            n = len(tr.history)
            ratio = sum(1 for _, c in tr.history if c > 0) / n
            enough = n >= self.min_frames and watched >= 0.8 * self.window_s
            if not tr.active:
                if enough and ratio >= self.trigger_ratio:
                    tr.active, tr.peak = True, max(c for _, c in tr.history)
                    events.append(AlarmEvent("ALARM_ON", lb, frame, time_s, tr.peak))
            else:
                tr.peak = max(tr.peak, best)
                if ratio <= self.release_ratio:
                    tr.active = False
                    events.append(AlarmEvent("ALARM_OFF", lb, frame, time_s, tr.peak))
        return events

    def active(self, label: str | None = None) -> bool:
        if label:
            return self._tracks[label].active
        return any(t.active for t in self._tracks.values())

    def suspected(self, label: str) -> bool:
        """Seen in the current window but not (yet) confirmed."""
        tr = self._tracks[label]
        return not tr.active and any(c > 0 for _, c in tr.history)

    def status(self) -> tuple[str, str]:
        """(level, text) for the on-screen banner. level is alarm | warning | clear."""
        if self.active("fire"):
            return "alarm", "FIRE ALARM"
        if self.active("smoke"):
            return "alarm", "SMOKE ALARM"
        for lb in ("fire", "smoke"):
            if lb in self._tracks and self.suspected(lb):
                return "warning", f"Possible {lb} - verifying"
        return "clear", "Monitoring - all clear"
