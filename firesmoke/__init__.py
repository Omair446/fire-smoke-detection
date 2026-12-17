"""firesmoke: YOLO-based fire & smoke detection for images, videos, webcams and CCTV streams."""
from .alarm import AlarmEvent, TemporalAlarm
from .detector import Detection, FireSmokeDetector, default_weights, summarize
from .draw import annotate_image, draw_banner, draw_detections
from .notify import Notifier
from .video import VideoProcessor, VideoResult, source_kind

__all__ = [
    "AlarmEvent", "TemporalAlarm", "Detection", "FireSmokeDetector", "default_weights", "summarize",
    "annotate_image", "draw_banner", "draw_detections", "Notifier",
    "VideoProcessor", "VideoResult", "source_kind",
]
__version__ = "1.0.0"
